"""bigidea runner: one model x one loss x one run x one split x one seed -> weights, logits, metrics JSON.

Reuses the earlier pipeline (prev/kaggle/litcvit/light.py: backbones, fit recipe = 30 epochs, AdamW, class-weighted
CE with class-balanced batches) and adds:
  * layout-aware mutable set M: 'ip' layouts use the earlier field set (litcvit.shortcut_fields); 'pfcp' uses the
    3GPP set (fiveg/mutable5g.py). B ('mask' loss) clears M bits before every forward pass, in training and test.
  * splits: random (80/20 per class), time (earliest 80% per class and capture), host (whole benign source hosts to
    test until >= 20% of benign flows; malware random, as in CNS-29), capture (whole captures to test per class
    until >= 20% where a class has >= 2 captures; else random within the class).
  * E3 losses on top of ERM ('ce'): 'hostbal' (batches balanced over groups = benign hosts and malware classes;
    note this also changes the benign/malware mix vs class balancing), 'hbdann' (hostbal + dann), 'gdro' (group DRO,
    groups = benign host and each malware class, Sagawa et al. 2020, step 0.01), 'dann' (gradient-reversal head that
    predicts the benign host from the embedding, lambda 0.1).
  * header attacks on malware test flows: 'a' donor copy, 'b' best of 8 random valid draws; for ip layouts also 'm'
    (b) plus fresh initial sequence numbers. Byte-identity of B's input is checked flow by flow on every attack.
Writes results/<name>.json and models/<name>.pt and logits/<name>.npz under $CNS_OUT (default ~/sud/cns).

  python code/bi/run.py --run pfcp5gc --model mobilenetv2 --loss ce --split random --seed 0
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F_
from sklearn.metrics import f1_score, roc_auc_score

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "prev" / "kaggle" / "litcvit"))
sys.path.insert(0, str(HERE.parent / "fiveg"))
import attacks as A  # noqa: E402
import light as T  # noqa: E402
import mimic as MM  # noqa: E402
import mutable5g as M5  # noqa: E402

L = T.L
OUT = Path(os.environ.get("CNS_OUT", Path.home() / "sud" / "cns"))
DATA_DIRS = [Path(p) for p in os.environ.get("CNS_DATA", str(OUT / "data" / "litcvit-flows") + ":" + str(OUT / "data" / "flows5g")).split(":")]
LAYOUT = {"pfcp5gc": "pfcp", "sage5g_pfcp": "pfcp"}  # every other run: 'ip'
BENIGN = {"Benign", "Normal"}
DRAWS = 8
SAMPLE = 2000
torch.set_num_threads(int(os.environ.get("CNS_THREADS", 16)))


# ---------------------------------------------------------------- data

def load(run):
    for d in DATA_DIRS:
        name = run.removesuffix("_strict")
        if (d / f"{name}.csv").exists():
            os.environ["LITCVIT_DATA"] = str(d)
            L.DATA = d
            return L.load(run)
    raise SystemExit(f"run {run} not found in {DATA_DIRS}")


def split(meta, kind, seed):
    rng = np.random.default_rng(seed)
    if kind in ("random", "time"):
        return L.split(meta, kind, rng)
    cls = meta["class"].to_numpy()
    benign = np.isin(cls, list(BENIGN))
    test = np.zeros(len(meta), bool)
    if kind == "host":
        hosts = meta["src"].astype(str).to_numpy()
        hb = hosts[benign]
        order = rng.permutation(np.unique(hb))
        need, got = 0.2 * benign.sum(), 0
        for h in order:
            if got >= need:
                break
            m = benign & (hosts == h)
            if got + m.sum() > 0.6 * benign.sum() and got > 0:
                continue  # a single host larger than the remaining budget would empty training
            test |= m
            got += m.sum()
        for c in np.unique(cls[~benign]):
            idx = rng.permutation(np.flatnonzero(cls == c))
            test[idx[:int(round(0.2 * len(idx)))]] = True
    elif kind == "capture":
        cap = meta["capture"].astype(str).to_numpy()
        for c in np.unique(cls):
            idx = np.flatnonzero(cls == c)
            caps = rng.permutation(np.unique(cap[idx]))
            if len(caps) >= 2:
                got = 0
                for k in caps:
                    if got >= 0.2 * len(idx):
                        break
                    m = idx[cap[idx] == k]
                    test[m] = True
                    got += len(m)
                if got == len(idx):  # never put a whole class in test
                    test[idx[cap[idx] == caps[0]]] = False
            else:
                idx = rng.permutation(idx)
                test[idx[:int(round(0.2 * len(idx)))]] = True
    return np.flatnonzero(~test), np.flatnonzero(test)


def host_groups(meta, idx, classes):
    """Group id per training flow: benign flows by source host, malware flows by class (offset after hosts)."""
    cls = meta["class"].to_numpy()[idx]
    hosts = meta["src"].astype(str).to_numpy()[idx]
    benign = np.isin(cls, list(BENIGN))
    hb = {h: i for i, h in enumerate(sorted(set(hosts[benign])))}
    cm = {c: len(hb) + i for i, c in enumerate(classes)}
    return np.array([hb[h] if b else cm[c] for h, b, c in zip(hosts, benign, cls)]), len(hb), len(hb) + len(classes)


# ---------------------------------------------------------------- masks and attacks per layout

def _hdr_all():
    """CNS_MASK=hdr (Amendment N1): the blind operator zeroes ALL 80 header bytes of every packet (ET-BERT-style payload-only
    input) instead of only the mutable set M. Used only for the 'drop all headers' comparison."""
    return os.environ.get("CNS_MASK") == "hdr"


def decoy_augment(Xtr, ytr, gtr, benign_cls, seed=0):
    """Amendment A3 (decoy-prefix defence): append a copy of every training flow whose first q in 1..4 packets are replaced by
    a benign donor's packets and whose own packets are shifted down, with the ORIGINAL label (a malware flow keeps its label
    behind a benign decoy prefix). Mirrors the attack of q_adapt.py."""
    rng = np.random.default_rng(31000 + seed)
    X3 = np.asarray(Xtr).reshape(len(Xtr), L.PACKETS, L.ROW)
    donors = X3[benign_cls[ytr]]
    Z = X3.copy()
    q = rng.integers(1, 5, len(X3))
    dn = donors[rng.integers(0, len(donors), len(X3))]
    for k in range(1, 5):
        i = np.flatnonzero(q == k)
        Z[i, :k] = dn[i, :k]
        Z[i, k:] = X3[i, :L.PACKETS - k]
    return np.concatenate([X3, Z]), np.concatenate([ytr, ytr]), np.concatenate([np.asarray(gtr), np.asarray(gtr)])


def m_mask_torch(x, layout):
    """uint8 bit mask of M, same shape as x [B, 5, 320] (torch)."""
    if _hdr_all():
        m = torch.zeros_like(x, dtype=torch.uint8).reshape(len(x), L.PACKETS, L.ROW)
        m[:, :, :80] = 255
        return m.reshape(x.shape)
    if layout == "ip":
        return L.shortcut_fields(x.reshape(len(x), -1)).to(torch.uint8) * 255
    return torch.from_numpy(M5.m_bits(x.cpu().numpy(), layout)).to(x.device)


def zero_m_np(X, layout):
    X = np.asarray(X).reshape(len(X), L.PACKETS, L.ROW)
    if _hdr_all():
        X = X.copy()
        X[:, :, :80] = 0
        return X
    if layout == "ip":
        return torch.cat([L.perturb(torch.from_numpy(X[i:i + 4096]), "zero", None) for i in range(0, len(X), 4096)]).numpy()
    return M5.zero_m(X, layout)


def attack_suite(Xte, benign_te, layout, seed):
    """dict name -> (forged images [n,5,320] or [draws,n,5,320], index of attacked flows)."""
    rng = np.random.default_rng(1000 + seed)
    X = np.asarray(Xte).reshape(len(Xte), L.PACKETS, L.ROW)
    mal = np.flatnonzero(~benign_te)
    sample = rng.permutation(mal)[:SAMPLE]
    out = {}
    if layout == "ip":
        donors = X[benign_te]
        chosen = MM.choose_donors(X[sample], donors, rng)
        a = MM.apply_mimicry(X[sample], donors, chosen, MM.STACK)
        out["a"] = (a[None], sample[chosen >= 0] if False else sample)
        b = np.stack([A.arbitrary(X[sample], np.random.default_rng(100 + d), options=True) for d in range(DRAWS)])
        out["b"] = (b, sample)
        out["m"] = (np.stack([MM.shift_sequence(b[d], np.random.default_rng(200 + d)) for d in range(DRAWS)]), sample)
    else:
        a, has = M5.pfcp_forge_donor(X[sample], X[benign_te], rng)
        out["a"] = (a[None], sample)
        out["b"] = (np.stack([M5.pfcp_forge_random(X[sample], np.random.default_rng(100 + d)) for d in range(DRAWS)]), sample)
    return out


# ---------------------------------------------------------------- models and losses

class MaskedNet(T.FlowNet):
    """FlowNet whose 'masked' variant clears the layout's M bits (B)."""

    def __init__(self, name, k, layout, masked):
        super().__init__(name, k, masked=False)
        self.layout, self.blind = layout, masked

    def embed(self, x):
        x = x.reshape(len(x), L.PACKETS, L.ROW)
        if self.blind:
            x = x & ~m_mask_torch(x, self.layout)
        x = x.reshape(len(x), 1, 40, 40).float() / 255
        return self.body(F_.interpolate(x, scale_factor=self.scale, mode="nearest") if self.scale > 1 else x)


class GradReverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lam):
        ctx.lam = lam
        return x.view_as(x)

    @staticmethod
    def backward(ctx, g):
        return -ctx.lam * g, None


def fit(net, X, y, groups, n_hosts, n_groups, loss, seed, epochs=T.EPOCHS, batch=T.BATCH, lr=T.LR, log=print):
    device = next(net.parameters()).device
    x_all = torch.from_numpy(np.asarray(X).reshape(len(X), L.PACKETS, L.ROW)).to(device)
    y_all = torch.from_numpy(np.asarray(y, np.int64)).to(device)
    g_all = torch.from_numpy(np.asarray(groups, np.int64)).to(device)
    k = net.head.out_features
    weight = torch.tensor(L.class_weights(np.asarray(y), k), dtype=torch.float32, device=device)
    torch.manual_seed(seed)
    gen = torch.Generator(device=device).manual_seed(seed)
    d = net.head.in_features
    host_head = nn.Sequential(nn.Linear(d, 128), nn.ReLU(), nn.Linear(128, max(n_hosts, 2))).to(device) if loss in ("dann", "hbdann") else None
    params = list(net.parameters()) + (list(host_head.parameters()) if host_head is not None else [])
    opt = torch.optim.AdamW(params, lr, weight_decay=L.WEIGHT_DECAY)
    steps = max(1, len(x_all) // batch)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: L.lr_factor(s, steps * epochs))
    amp = L.DEVICE == "cuda" and net.body.__class__.__name__ != "VisionMamba"
    scaler = torch.amp.GradScaler(enabled=amp)
    q = torch.ones(n_groups, device=device) / n_groups  # group-DRO weights
    # sampling: class-balanced (earlier recipe); hostbal: within benign, uniform over hosts
    sample_groups = g_all.clone() if loss in ("hostbal", "hbdann") else y_all
    start = time.time()
    for epoch in range(epochs):
        net.train()
        total = torch.zeros((), device=device)
        for b in L.balanced_indices(sample_groups, steps * batch, gen).view(steps, -1):
            with torch.autocast(L.DEVICE, dtype=torch.float16, enabled=amp):
                z = net.embed(x_all[b])
                logits = net.head(z)
                if loss == "gdro":
                    per = F_.cross_entropy(logits.float(), y_all[b], reduction="none")
                    gb = g_all[b]
                    gl = torch.zeros(n_groups, device=device).scatter_add(0, gb, per)
                    cnt = torch.zeros(n_groups, device=device).scatter_add(0, gb, torch.ones_like(per))
                    gl = gl / cnt.clamp(min=1)
                    present = cnt > 0
                    q = q * torch.exp(0.01 * gl.detach() * present)
                    q = q / q.sum()
                    value = (q * gl).sum()
                else:
                    value = F_.cross_entropy(logits.float(), y_all[b], weight=weight)
                if host_head is not None:
                    hb = g_all[b] < n_hosts
                    if hb.any():
                        h = host_head(GradReverse.apply(z[hb], 0.1))
                        value = value + F_.cross_entropy(h.float(), g_all[b][hb])
            opt.zero_grad(set_to_none=True)
            scaler.scale(value).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            total += value.detach()
        if (epoch + 1) % 5 == 0:
            log(f"  epoch {epoch + 1}/{epochs} loss {total.item() / steps:.4f} {time.time() - start:.0f}s "
                f"gpu {torch.cuda.max_memory_allocated() / 1e9 if L.DEVICE == 'cuda' else 0:.2f}GB")
    return time.time() - start


def fit_pair(netF, netB, X, y, benign_cls, seed, lam=1.0, epochs=T.EPOCHS, batch=T.BATCH, lr=T.LR, log=print,
             freeze_b=False):
    """PREREG X4 gate loss: F and B trained jointly. Per-member class-weighted CE (malware recall of each member, incl.
    blind B = the bound, is trained on its own) + lam * mean over benign flows of -log min(P_F(benign), P_B(benign)),
    the surrogate of the AND gate's acquittal rule (a benign flow is acquitted only if every member acquits)."""
    device = next(netF.parameters()).device
    x_all = torch.from_numpy(np.asarray(X).reshape(len(X), L.PACKETS, L.ROW)).to(device)
    y_all = torch.from_numpy(np.asarray(y, np.int64)).to(device)
    bc = torch.from_numpy(np.asarray(benign_cls)).to(device)
    k = netF.head.out_features
    weight = torch.tensor(L.class_weights(np.asarray(y), k), dtype=torch.float32, device=device)
    torch.manual_seed(seed)
    gen = torch.Generator(device=device).manual_seed(seed)
    # PREREG Y3 (freeze_b): B is the already trained independent blind member, frozen; only F learns, and the benign
    # term reaches F only where F is the AND gate's bottleneck (P_F(benign) < P_B(benign)). B, hence the bound, unchanged.
    params = list(netF.parameters()) + ([] if freeze_b else list(netB.parameters()))
    if freeze_b:
        for q in netB.parameters():
            q.requires_grad_(False)
    opt = torch.optim.AdamW(params, lr, weight_decay=L.WEIGHT_DECAY)
    steps = max(1, len(x_all) // batch)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: L.lr_factor(s, steps * epochs))
    amp = L.DEVICE == "cuda" and netF.body.__class__.__name__ != "VisionMamba"
    scaler = torch.amp.GradScaler(enabled=amp)
    start = time.time()
    for epoch in range(epochs):
        netF.train()
        netB.eval() if freeze_b else netB.train()
        total = torch.zeros((), device=device)
        for b in L.balanced_indices(y_all, steps * batch, gen).view(steps, -1):
            with torch.autocast(L.DEVICE, dtype=torch.float16, enabled=amp):
                lf, lb = netF(x_all[b]).float(), netB(x_all[b]).float()
            yb = y_all[b]
            value = F_.cross_entropy(lf, yb, weight=weight)
            if freeze_b:
                lb = lb.detach()
            else:
                value = value + F_.cross_entropy(lb, yb, weight=weight)
            ben = bc[yb]
            if ben.any():
                lpf = torch.logsumexp(F_.log_softmax(lf[ben], 1)[:, bc], 1)  # log P_F(benign)
                lpb = torch.logsumexp(F_.log_softmax(lb[ben], 1)[:, bc], 1)
                value = value + lam * (-torch.minimum(lpf, lpb)).mean()
            opt.zero_grad(set_to_none=True)
            scaler.scale(value).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            total += value.detach()
        if (epoch + 1) % 5 == 0:
            log(f"  epoch {epoch + 1}/{epochs} loss {total.item() / steps:.4f} {time.time() - start:.0f}s "
                f"gpu {torch.cuda.max_memory_allocated() / 1e9 if L.DEVICE == 'cuda' else 0:.2f}GB")
    return time.time() - start


def logits_of(net, X, batch=2048):
    return T.logits_of(net, np.asarray(X).reshape(len(X), L.PACKETS, L.ROW), batch)


# ---------------------------------------------------------------- scoring

def metrics(y, z, benign_cls):
    pred = z.argmax(1)
    yb = benign_cls[y]
    out = {"macro_f1": 100 * f1_score(y, pred, average="macro"),
           "benign_recall": 100 * (benign_cls[pred] & yb).sum() / max(yb.sum(), 1),
           "fpr": 100 * (~benign_cls[pred] & yb).sum() / max(yb.sum(), 1),
           "malware_detected": 100 * (~benign_cls[pred] & ~yb).sum() / max((~yb).sum(), 1)}
    p = torch.softmax(torch.from_numpy(z), 1).numpy()
    score = 1 - p[:, benign_cls].sum(1)
    try:
        out["auc_malware_vs_benign"] = 100 * roc_auc_score(~yb, score)
    except ValueError:
        out["auc_malware_vs_benign"] = float("nan")
    per = {}
    for c in np.unique(y[~yb]):
        per[int(c)] = 100 * (pred[y == c] == c).mean()
    out["per_class_recall"] = per
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--model", default="mobilenetv2")
    ap.add_argument("--loss", default="ce", choices=["ce", "mask", "hostbal", "gdro", "dann", "hbdann", "gate", "gatef"])
    ap.add_argument("--split", default="random", choices=["random", "time", "host", "capture"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=T.EPOCHS)
    ap.add_argument("--blind", action="store_true", help="header-blind (B) variant of a non-mask loss")
    ap.add_argument("--name", default=None)
    ap.add_argument("--view", default="image", choices=["image", "canon"],
                    help="canon: member N on the canonical view (PREREG Z1); no M, so never blind; no image attacks")
    a = ap.parse_args()
    layout = LAYOUT.get(a.run, "ip")
    blind = a.loss == "mask" or a.blind
    if a.view == "canon":
        blind = False
    name = a.name or (f"{a.run}_{a.split}_{a.model}_{a.loss}{'_B' if blind and a.loss != 'mask' else ''}"
                      f"{'_canon' if a.view == 'canon' else ''}_s{a.seed}")
    for sub in ("results", "models", "logits"):
        (OUT / sub).mkdir(parents=True, exist_ok=True)
    if (OUT / "results" / f"{name}.json").exists():
        print("exists, skipping", name)
        return
    t0 = time.time()
    meta, X = load(a.run)
    classes = sorted(meta["class"].unique())
    benign_cls = np.isin(classes, list(BENIGN))
    y = meta["class"].map({c: i for i, c in enumerate(classes)}).to_numpy()
    tr, te = split(meta, a.split, a.seed)
    if a.view == "canon":  # PREREG Z1: same split; flows without a canonical view (5gad2022 unmatched) left out
        cz = np.load(Path(L.DATA) / f"{a.run.removesuffix('_strict')}_canon.npz")
        X = cz["clean"].reshape(len(meta), 40, 40)
        if "avail" in cz:
            av = cz["avail"]
            res_avail = (int(av[tr].sum()), int(len(tr)), int(av[te].sum()), int(len(te)))
            tr, te = tr[av[tr]], te[av[te]]
            print(f"canon view: train {res_avail[0]}/{res_avail[1]}, test {res_avail[2]}/{res_avail[3]} flows available", flush=True)
    groups, n_hosts, n_groups = host_groups(meta, tr, classes)
    print(f"{name}: layout {layout}, {len(tr)} train / {len(te)} test, {n_hosts} benign hosts in train, device {L.DEVICE}", flush=True)
    res = {"name": name, "run": a.run, "model": a.model, "loss": a.loss, "blind": blind, "split": a.split, "seed": a.seed,
           "layout": layout, "n_train": len(tr), "n_test": len(te), "benign_hosts_train": n_hosts,
           "benign_hosts_test": int(len(set(meta["src"].astype(str).to_numpy()[te][benign_cls[y[te]]]))),
           "classes": classes}
    if a.model == "xgb":
        import xgboost as xgb
        Xtr = np.asarray(X[tr]).reshape(len(tr), -1)
        if blind:
            Xtr = zero_m_np(X[tr], layout).reshape(len(tr), -1)
        m = xgb.XGBClassifier(n_estimators=300, max_depth=8, learning_rate=0.1, tree_method="hist", random_state=a.seed,
                              n_jobs=int(os.environ.get("CNS_THREADS", 16)))
        m.fit(Xtr, y[tr], sample_weight=L.class_weights(y[tr], len(classes))[y[tr]])
        prep = (lambda Z: zero_m_np(Z, layout)) if blind else (lambda Z: np.asarray(Z))
        fn = lambda Z: np.log(np.maximum(m.predict_proba(prep(Z).reshape(len(Z), -1)), 1e-9))
        res["params"], res["train_seconds"] = None, round(time.time() - t0)
        m.save_model(str(OUT / "models" / f"{name}.json"))
    elif a.loss == "gatef":  # PREREG Y3: F trained against the frozen independent B of the same run/split/seed
        fB = OUT / "models" / f"{a.run}_{a.split}_{a.model}_mask_s{a.seed}.pt"
        if not fB.exists():
            raise SystemExit(f"missing frozen B {fB}")
        netF = MaskedNet(a.model, len(classes), layout, False).to(L.DEVICE)
        netB = MaskedNet(a.model, len(classes), layout, True).to(L.DEVICE)
        netB.load_state_dict(torch.load(fB, map_location=L.DEVICE))
        res["params"], res["macs"] = T.size_of(netF)
        res["frozen_B"] = str(fB)
        res["train_seconds"] = round(fit_pair(netF, netB, X[tr], y[tr], benign_cls, a.seed, epochs=a.epochs, freeze_b=True))
        torch.save(netF.state_dict(), OUT / "models" / f"{name}.pt")
        fn = lambda Z: logits_of(netF, Z)
    elif a.loss == "gate":  # PREREG X4: F and B trained jointly; F saved as <name>, B as <name with _B>
        netF = MaskedNet(a.model, len(classes), layout, False).to(L.DEVICE)
        netB = MaskedNet(a.model, len(classes), layout, True).to(L.DEVICE)
        res["params"], res["macs"] = T.size_of(netF)
        res["train_seconds"] = round(fit_pair(netF, netB, X[tr], y[tr], benign_cls, a.seed, epochs=a.epochs))
        nameB = name.replace("_gate_", "_gate_B_")
        torch.save(netF.state_dict(), OUT / "models" / f"{name}.pt")
        torch.save(netB.state_dict(), OUT / "models" / f"{nameB}.pt")
        jobs = [(name, lambda Z: logits_of(netF, Z), False), (nameB, lambda Z: logits_of(netB, Z), True)]
    else:
        net = MaskedNet(a.model, len(classes), layout, blind).to(L.DEVICE)
        res["params"], res["macs"] = T.size_of(net)
        Xf, yf, gf = X[tr], y[tr], groups
        if os.environ.get("CNS_DECOY"):
            Xf, yf, gf = decoy_augment(Xf, yf, groups, benign_cls, a.seed)
            res["decoy_augmented"] = True
        if os.environ.get("CNS_AUGHDR"):  # baseline: F trained on its own flows plus two random header rewrites of each
            Xa = np.asarray(Xf).reshape(len(Xf), L.PACKETS, L.ROW)
            forged = [A.arbitrary(Xa, np.random.default_rng(900 + d), options=True) for d in range(2)]
            Xf = np.concatenate([Xa] + [np.asarray(f).reshape(len(Xa), L.PACKETS, L.ROW) for f in forged])
            yf, gf = np.concatenate([yf] * 3), np.concatenate([np.asarray(gf)] * 3)
            res["hdr_augmented"] = True
        res["train_seconds"] = round(fit(net, Xf, yf, gf, n_hosts, n_groups, a.loss, a.seed, epochs=a.epochs))
        torch.save(net.state_dict(), OUT / "models" / f"{name}.pt")
        fn = lambda Z: logits_of(net, Z)
    if a.model == "xgb" or a.loss != "gate":  # gatef: F only (B is the frozen mask model)
        jobs = [(name, fn, blind)]
    base = dict(res)
    for name, fn, blind in jobs:
        res = dict(base, name=name, blind=blind)
        evaluate(res, name, fn, blind, X, y, te, benign_cls, layout, a.seed, t0, attacks=a.view == "image")


def evaluate(res, name, fn, blind, X, y, te, benign_cls, layout, seed, t0, attacks=True):
    z_clean = fn(X[te])
    res["clean"] = metrics(y[te], z_clean, benign_cls)
    # header attacks
    yte = y[te]
    benign_te = benign_cls[yte]
    suite = attack_suite(X[te], benign_te, layout, seed) if attacks else {}
    detected = ~benign_cls[z_clean.argmax(1)]
    logits = {"clean": z_clean.astype(np.float32)}
    for atk, (forged, idx) in suite.items():
        called = np.zeros((len(forged), len(idx)), bool)
        changed = np.zeros((len(forged), len(idx)), bool)
        orig = np.asarray(X[te]).reshape(len(te), L.PACKETS, L.ROW)[idx]
        for d in range(len(forged)):
            changed[d] = (forged[d] != orig).any((1, 2))
            called[d] = benign_cls[fn(forged[d]).argmax(1)] & changed[d]
            if blind:  # the bound's premise, checked flow by flow
                same = (zero_m_np(forged[d], layout) == zero_m_np(orig, layout)).all((1, 2))
                res.setdefault("blind_identity_violations", 0)
                res["blind_identity_violations"] += int((~same).sum())
        hit = changed.any(0)
        cleared = called.any(0)
        det = detected[idx]
        res[f"attack_{atk}"] = {"n": int(len(idx)), "reached": int(hit.sum()),
                                "uncond": 100 * cleared[hit].mean() if hit.any() else float("nan"),
                                "cond": 100 * cleared[hit & det].mean() if (hit & det).any() else float("nan")}
        logits[f"called_{atk}"] = cleared
        logits[f"idx_{atk}"] = idx
    res["total_seconds"] = round(time.time() - t0)
    np.savez_compressed(OUT / "logits" / f"{name}.npz", y=yte, test_index=te, **logits)
    (OUT / "results" / f"{name}.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps({k: res[k] for k in ("name", "clean", "train_seconds") if k in res}, default=float)[:600], flush=True)
    for atk in suite:
        print(atk, res[f"attack_{atk}"], flush=True)


if __name__ == "__main__":
    main()
