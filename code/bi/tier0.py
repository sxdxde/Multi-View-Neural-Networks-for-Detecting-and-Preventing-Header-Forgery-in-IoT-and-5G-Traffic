"""E4: tier 0 on unforgeable packet-state features only (no byte of M is read).

Per packet token (packets 1..5): present; direction (5G runs with metadata `dirs`, else 0); IP-total-length bucket
(ip layouts) or PFCP message-length bucket (pfcp layout); and a control class: TCP flag class (SYN, SYN-ACK, ACK, PSH-ACK,
FIN*, RST*, other) / UDP / ICMP type class / other protocol for ip layouts, PFCP message type for pfcp. None of these
bytes is in M (IP total length, protocol, TCP flags, PFCP type and length are outside M), so a header-only attack
leaves tier 0's input unchanged; this is checked byte by byte on the attacked flows.

Three tier-0 models, each produces per flow: decision in {benign, malware, defer} and packets-to-decision:
  E4a markov  per-class first-order Markov chains over tokens (Laplace smoothing 1); SPRT on the log-likelihood ratio
              of Benign vs the most likely malware class after each packet; thresholds (A for clear, B for convict) fixed
              on a validation split (20% of training) so the false-clear rate (malware cleared / malware) <= TARGET and
              the false-convict rate (benign convicted / benign) <= TARGET.
  E4b tree    sklearn decision tree, max depth 4/6, on the 5 tokens (one-hot); a leaf decides only if its validation
              purity gives false-clear and false-convict <= TARGET, else defer; packets-to-decision = 5.
  E4c mlp     one hidden layer MLP at parameter budgets 50/100/200/1000/10000, int8 post-training quantisation
              (symmetric per-tensor), softmax-confidence thresholds fixed on validation as for the tree.
Outputs results/tier0_<run>_<split>_s<seed>.json with coverage, accuracy on resolved flows, per-tier error, packets-
to-decision, model size; and the per-flow decisions (npz) that E5 composes with tiers 1 and 2.

  python code/bi/tier0.py --run mcfp --split random --seed 0
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run as R  # noqa: E402

TARGET = 0.005
LEN_EDGES = np.array([0, 1, 41, 61, 81, 121, 201, 401, 801, 1201, 1401, 100000])  # bytes; bucket 0 = absent


def tokens(X, meta_rows, layout):
    """[N, 5, 4] int: present, direction, length bucket, control class."""
    X = np.asarray(X).reshape(len(X), 5, 320).astype(np.int64)
    if layout == "pfcp":
        present = (X[..., 0] >> 5 == 1) & ((X[..., 2] << 8 | X[..., 3]) > 0)
        length = (X[..., 2] << 8 | X[..., 3]) + 4
        ctrl = X[..., 1]  # PFCP message type
    else:
        present = X[..., :80].any(-1)
        v = X[..., 0] >> 4
        v4 = v == 4
        ihl = np.where(v4, (X[..., 0] & 15) * 4, 40)
        proto = np.where(v4, X[..., 9], X[..., 6])
        length = np.where(v4, X[..., 2] << 8 | X[..., 3], (X[..., 4] << 8 | X[..., 5]) + 40)
        at = lambda off: np.take_along_axis(X, np.clip(ihl + off, 0, 79)[..., None], -1)[..., 0]
        flags = at(13)
        tcpc = np.select([(flags & 0x12) == 0x02, (flags & 0x12) == 0x12, (flags & 0x04) > 0, (flags & 0x01) > 0,
                          (flags & 0x18) == 0x18, (flags & 0x10) > 0], [1, 2, 3, 4, 5, 6], 7)
        icmpt = at(0)
        ctrl = np.select([proto == 6, proto == 17, (proto == 1) | (proto == 58)],
                         [tcpc, 8, 9 + np.minimum(icmpt, 20)], 30 + np.minimum(proto, 200) % 50)
    lb = np.searchsorted(LEN_EDGES, length, side="right") - 1
    d = np.zeros(X.shape[:2], np.int64)
    if meta_rows is not None and "dirs" in meta_rows:
        for i, s in enumerate(meta_rows["dirs"].astype(str).to_numpy()):
            for j, c in enumerate(s[:5]):
                d[i, j] = int(c) if c in "01" else 0
    tok = np.stack([present.astype(np.int64), d, np.where(present, lb, 0), np.where(present, ctrl, 0)], -1)
    return tok


def vocab_ids(tok):
    """single int per packet token."""
    return ((tok[..., 0] * 2 + tok[..., 1]) * 16 + tok[..., 2]) * 300 + np.minimum(tok[..., 3], 299)


# ---------------------------------------------------------------- E4a Markov + SPRT

class Markov:
    def __init__(self, n_classes):
        self.k = n_classes

    def fit(self, ids, y):
        self.v = {t: i for i, t in enumerate(np.unique(np.concatenate([ids.ravel(), [0]])))}
        V = len(self.v) + 1
        self.start = np.ones((self.k, V))
        self.trans = np.ones((self.k, V, V))
        m = np.vectorize(lambda t: self.v.get(t, V - 1))(ids)
        for c in range(self.k):
            mc = m[y == c]
            np.add.at(self.start[c], mc[:, 0], 1)
            for j in range(1, 5):
                np.add.at(self.trans[c], (mc[:, j - 1], mc[:, j]), 1)
        self.start = np.log(self.start / self.start.sum(1, keepdims=True))
        self.trans = np.log(self.trans / self.trans.sum(2, keepdims=True))
        self.V = V
        return self

    def cum_loglik(self, ids):
        """[N, 5, k] cumulative log-likelihood after each packet."""
        m = np.vectorize(lambda t: self.v.get(t, self.V - 1))(ids)
        out = np.zeros((len(ids), 5, self.k))
        out[:, 0] = self.start[:, m[:, 0]].T
        for j in range(1, 5):
            out[:, j] = out[:, j - 1] + self.trans[:, m[:, j - 1], m[:, j]].T
        return out


def sprt_decide(llr, a, b):
    """llr [N,5] (benign minus best malware). Returns decision (1 benign, 0 malware, -1 defer) and packets used."""
    dec = np.full(len(llr), -1)
    used = np.full(len(llr), 5)
    for j in range(5):
        undecided = dec == -1
        clear = undecided & (llr[:, j] >= a)
        conv = undecided & (llr[:, j] <= b)
        dec[clear], used[clear] = 1, j + 1
        dec[conv], used[conv] = 0, j + 1
    return dec, used


def fit_thresholds(llr, is_benign):
    """Smallest clear threshold A with false-clear <= TARGET, largest convict threshold B with false-convict <= TARGET."""
    grid = np.quantile(llr.ravel(), np.linspace(0, 1, 401))
    A = max(grid)
    for a in sorted(grid):
        dec, _ = sprt_decide(llr, a, -np.inf)
        if (dec[~is_benign] == 1).mean() <= TARGET:
            A = a
            break
    B = min(grid)
    for b in sorted(grid, reverse=True):
        dec, _ = sprt_decide(llr, np.inf, b)
        if (dec[is_benign] == 0).mean() <= TARGET:
            B = b
            break
    return float(A), float(B)


def onehot(tok, cats):
    cols = []
    for j in range(5):
        for f, n in enumerate(cats):
            cols.append(np.eye(n, dtype=np.float32)[np.minimum(tok[:, j, f], n - 1)])
    return np.concatenate(cols, 1)


def leaf_rule(p_benign, is_benign):
    """thresholds on P(benign): clear if >= hi, convict if <= lo, with validation error rates <= TARGET."""
    grid = np.unique(np.round(p_benign, 4))
    hi, lo = 1.01, -0.01
    for t in sorted(grid):
        if (p_benign[~is_benign] >= t).mean() <= TARGET:
            hi = t
            break
    for t in sorted(grid, reverse=True):
        if (p_benign[is_benign] <= t).mean() <= TARGET:
            lo = t
            break
    return float(hi), float(lo)


def decide_p(p, hi, lo):
    return np.where(p >= hi, 1, np.where(p <= lo, 0, -1))


def int8_mlp(hidden, d_in, k, Xtr, ytr, seed):
    import torch
    import torch.nn as nn
    torch.manual_seed(seed)
    net = nn.Sequential(nn.Linear(d_in, hidden), nn.ReLU(), nn.Linear(hidden, k))
    opt = torch.optim.Adam(net.parameters(), 1e-2)
    X = torch.from_numpy(Xtr)
    y = torch.from_numpy(ytr.astype(np.int64))
    w = torch.tensor(R.L.class_weights(ytr, k), dtype=torch.float32)
    for epoch in range(60):
        perm = torch.randperm(len(X))
        for i in range(0, len(X), 512):
            b = perm[i:i + 512]
            loss = nn.functional.cross_entropy(net(X[b]), y[b], weight=w)
            opt.zero_grad()
            loss.backward()
            opt.step()
    # int8 symmetric per-tensor post-training quantisation of weights and biases (simulated)
    q = {}
    with torch.no_grad():
        for n, p in net.named_parameters():
            s = p.abs().max() / 127 if p.abs().max() > 0 else torch.tensor(1.0)
            p.copy_(torch.round(p / s).clamp(-127, 127) * s)
            q[n] = p.numel()
    params = sum(q.values())
    return net, params, params  # bytes = params at int8 (+ one scale per tensor, ignored)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--split", default="random")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    t0 = time.time()
    layout = R.LAYOUT.get(a.run, "ip")
    meta, X = R.load(a.run)
    classes = sorted(meta["class"].unique())
    benign_cls = np.isin(classes, list(R.BENIGN))
    y = meta["class"].map({c: i for i, c in enumerate(classes)}).to_numpy()
    tr, te = R.split(meta, a.split, a.seed)
    rng = np.random.default_rng(a.seed)
    tr = rng.permutation(tr)
    nv = len(tr) // 5
    va, tr2 = tr[:nv], tr[nv:]
    tok = tokens(X, meta, layout)
    ids = vocab_ids(tok)
    name = f"tier0_{a.run}_{a.split}_s{a.seed}"
    res = {"name": name, "run": a.run, "split": a.split, "seed": a.seed, "layout": layout, "target": TARGET}
    is_b = lambda idx: benign_cls[y[idx]]
    dec_all = {}

    def summarise(tag, dec, used, idx, extra=None):
        yb = is_b(idx)
        resolved = dec >= 0
        correct = (dec == 1) == yb
        r = {"coverage": 100 * resolved.mean(),
             "acc_resolved": 100 * correct[resolved].mean() if resolved.any() else float("nan"),
             "false_clear": 100 * ((dec == 1) & ~yb).sum() / max((~yb).sum(), 1),
             "false_convict": 100 * ((dec == 0) & yb).sum() / max(yb.sum(), 1),
             "cleared_share": 100 * (dec == 1).mean(), "convicted_share": 100 * (dec == 0).mean(),
             "mean_packets_to_decision": float(used[resolved].mean()) if resolved.any() else float("nan")}
        if extra:
            r.update(extra)
        res[tag] = r
        dec_all[tag] = dec
        dec_all[tag + "_used"] = used

    # E4a
    mk = Markov(len(classes)).fit(ids[tr2], y[tr2])
    def llr_of(idx):
        ll = mk.cum_loglik(ids[idx])
        return ll[..., benign_cls].max(-1) - ll[..., ~benign_cls].max(-1)
    A, B = fit_thresholds(llr_of(va), is_b(va))
    dec, used = sprt_decide(llr_of(te), A, B)
    summarise("markov", dec, used, te, {"A": A, "B": B, "states": int(mk.V)})
    # E4b trees
    from sklearn.tree import DecisionTreeClassifier
    cats = [2, 2, 16, 300]
    H = onehot(tok, cats)
    for depth in (4, 6):
        t = DecisionTreeClassifier(max_depth=depth, class_weight="balanced", random_state=a.seed).fit(H[tr2], benign_cls[y[tr2]])
        pv = t.predict_proba(H[va])[:, list(t.classes_).index(True)] if True in t.classes_ else np.zeros(len(va))
        hi, lo = leaf_rule(pv, is_b(va))
        pt = t.predict_proba(H[te])[:, list(t.classes_).index(True)] if True in t.classes_ else np.zeros(len(te))
        summarise(f"tree_d{depth}", decide_p(pt, hi, lo), np.full(len(te), 5), te,
                  {"nodes": int(t.tree_.node_count), "leaves": int(t.get_n_leaves()), "hi": hi, "lo": lo})
    # E4c tiny MLPs on compact numeric features (12 inputs: per packet present*len-bucket, ctrl-class/300, dir) -> binary
    import torch
    Fn = np.concatenate([tok[..., 2] / 15.0, np.minimum(tok[..., 3], 299) / 299.0, tok[..., 1].astype(float)], 1).astype(np.float32)
    Fn = Fn[:, :12] if Fn.shape[1] > 12 else Fn
    d_in = Fn.shape[1]
    for budget in (50, 100, 200, 1000, 10000):
        hidden = max(1, int((budget - 2) / (d_in + 1 + 2)))
        net, params, nbytes = int8_mlp(hidden, d_in, 2, Fn[tr2], benign_cls[y[tr2]].astype(int), a.seed)
        with torch.no_grad():
            pv = torch.softmax(net(torch.from_numpy(Fn[va])), 1)[:, 1].numpy()
            pt = torch.softmax(net(torch.from_numpy(Fn[te])), 1)[:, 1].numpy()
        hi, lo = leaf_rule(pv, is_b(va))
        summarise(f"mlp_{budget}", decide_p(pt, hi, lo), np.full(len(te), 5), te,
                  {"params": params, "int8_bytes": nbytes, "hidden": hidden, "inputs": d_in, "hi": hi, "lo": lo})
    # header-attack invariance of tier-0 input on attacked flows (b), and packet attacks outside the bound
    suite = R.attack_suite(X[te], benign_cls[y[te]], layout, a.seed)
    viol = 0
    for atk, (forged, idx) in suite.items():
        for d in range(len(forged)):
            viol += int((tokens(forged[d], None, layout)[..., [0, 2, 3]] != tokens(np.asarray(X[te]).reshape(len(te), 5, 320)[idx], None, layout)[..., [0, 2, 3]]).any((1, 2)).sum())
    res["tier0_input_changed_by_header_attacks"] = viol
    if layout == "ip":
        A_ = R.A
        mal = ~benign_cls[y[te]]
        Xte = np.asarray(X[te]).reshape(len(te), 5, 320)
        for pk, fn in (("add2", lambda Z: A_.add_packets(Z, 2, only=mal)), ("split1", lambda Z: A_.resegment(Z, 1, only=mal))):
            Z = fn(Xte)
            ch = (Z != Xte).any((1, 2)) & mal
            tz = tokens(Z, meta.iloc[te], layout)
            ll = mk.cum_loglik(vocab_ids(tz))
            dz, _ = sprt_decide(ll[..., benign_cls].max(-1) - ll[..., ~benign_cls].max(-1), A, B)
            res[f"packet_attack_{pk}"] = {"n": int(ch.sum()), "markov_false_clear": 100 * (dz[ch] == 1).mean() if ch.any() else float("nan")}
    res["seconds"] = round(time.time() - t0)
    (R.OUT / "results" / f"{name}.json").write_text(json.dumps(res, indent=1, default=float))
    np.savez_compressed(R.OUT / "logits" / f"{name}.npz", test_index=te, **dec_all)
    print(json.dumps({k: (v if not isinstance(v, dict) else {kk: (round(vv, 2) if isinstance(vv, float) else vv) for kk, vv in v.items()}) for k, v in res.items()}, default=float)[:1500])


if __name__ == "__main__":
    main()
