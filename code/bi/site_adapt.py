"""Extension Z3 / Z4 (PREREG 'Extension Z', amendment Z-3/4): fixing benign-host shift at deployment, bound certified.

Scenario: the detector is deployed at a site whose benign hosts it never saw (host split). Before going live it records
a short benign capture of the site: the EARLIEST 20% (by first-packet time) of each held-out benign host's flows
(S_cal). Evaluation uses the later flows of the same hosts (S_eval). Malware test flows are split into two class-
stratified halves: M_cal (calibration / certification only, never trained on) and M_eval.
  BAG        : host-split members F (ce), B (mask), C (XGBoost length features), all argmax.
  Z3-Fcal    : F's clear threshold chosen on S_cal + M_cal (attack recall on M_cal >= BAG's - 0.1 pt). Bound untouched.
  Z3-budget  : (t_F, t_B, t_C) chosen on S_cal + M_cal; blind miss on M_cal certified <= 1% (Clopper-Pearson,
               Bonferroni over 64 blind configurations); attack recall >= BAG's - 0.5 pt.
  Z4-adapt   : F, B fine-tuned 5 epochs (same recipe) on training flows + S_cal (S_cal replicated to about half of the
               benign pool); C refit with the same data. All argmax. B stays header-blind by construction.
  Z4-budget  : Z4-adapt members + Z3-budget threshold selection (certification on M_cal, never trained on).
All scored on S_eval + M_eval; header attacks a/b(/m) on M_eval flows with each method's blind bound.

  python code/bi/site_adapt.py --run mcfp --seed 0
"""
import argparse
import copy
import itertools
import json
import time

import numpy as np
from sklearn.metrics import f1_score

import x_ext as X
from x_ext import E5, R, T, L
import yfa as Y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--frac", type=float, default=0.2, help="Z6a: site capture fraction (registered Z4: 0.2)")
    ap.add_argument("--adabn", action="store_true", help="Z6b: label-free adaptation (BatchNorm statistics only)")
    ap.add_argument("--poison", type=float, default=0.0,
                    help="Z6c: add poison flows (one malware class, labelled benign) = this fraction of S_cal")
    ap.add_argument("--tag", default="", help="scratch suffix for smoke runs")
    ap.add_argument("--fst", action="store_true",
                    help="Amendment Q2: fixed-sequence certification (alpha/2 per member family) + guard variants")
    a = ap.parse_args()
    suffix = a.tag + ("_fst" if a.fst else "") + ("" if a.frac == 0.2 else f"_f{int(round(100 * a.frac)):02d}") + ("_adabn" if a.adabn else "") + \
        (f"_p{int(round(100 * a.poison)):02d}" if a.poison else "")
    t0 = time.time()
    layout = R.LAYOUT.get(a.run, "ip")
    meta, Xall = R.load(a.run)
    classes = sorted(meta["class"].unique())
    k = len(classes)
    bc = np.isin(classes, list(R.BENIGN))
    first_benign = int(np.flatnonzero(bc)[0])
    y = meta["class"].map({c: i for i, c in enumerate(classes)}).to_numpy()
    tr, te = R.split(meta, "host", a.seed)
    X3 = np.asarray(Xall).reshape(len(Xall), 5, 320)
    yb_all = bc[y]
    # ---- site calibration capture: earliest 20% of each held-out benign host's flows
    src = meta["src"].astype(str).to_numpy()
    ts = meta["ts_first"].astype(float).to_numpy()
    ben_te = te[yb_all[te]]
    s_cal = []
    for h in np.unique(src[ben_te]):
        f = ben_te[src[ben_te] == h]
        f = f[np.argsort(ts[f], kind="stable")]
        s_cal.extend(f[:int(np.floor(a.frac * len(f)))].tolist())
    s_cal = np.array(sorted(s_cal), int)
    # S_eval is always the flows after the 20% capture, so every capture fraction is scored on the same flows
    s_cap20 = []
    for h in np.unique(src[ben_te]):
        f = ben_te[src[ben_te] == h]
        f = f[np.argsort(ts[f], kind="stable")]
        s_cap20.extend(f[:int(np.floor(0.2 * len(f)))].tolist())
    s_eval = np.setdiff1d(ben_te, np.array(s_cap20, int))
    rng = np.random.default_rng(7000 + a.seed)
    mal_te = te[~yb_all[te]]
    m_cal, m_eval = [], []
    for c in np.unique(y[mal_te]):
        idx = rng.permutation(mal_te[y[mal_te] == c])
        m_cal.extend(idx[1::2].tolist())
        m_eval.extend(idx[0::2].tolist())
    m_cal, m_eval = np.array(sorted(m_cal), int), np.array(sorted(m_eval), int)
    poison, poison_cls = np.zeros(0, int), None
    if a.poison:
        # targeted attacker: the malware class with most test flows; poison flows are its TRAINING flows, which leave
        # the training pool (so the model never sees them as malware) and enter the site capture labelled benign.
        poison_cls = int(np.bincount(y[mal_te], minlength=k).argmax())
        n_p = int(round(a.poison * len(s_cal)))
        cand = rng.permutation(tr[y[tr] == poison_cls])
        poison = np.sort(cand[:n_p])
        tr = np.setdiff1d(tr, poison)
    cal = np.concatenate([s_cal, m_cal])
    ev = np.concatenate([s_eval, m_eval])
    mdir = R.OUT / "models"
    fF, fB = mdir / f"{a.run}_host_mobilenetv2_ce_s{a.seed}.pt", mdir / f"{a.run}_host_mobilenetv2_mask_s{a.seed}.pt"
    for f in (fF, fB):
        if not f.exists():
            raise SystemExit(f"missing {f}")
    F0 = E5.load_net(fF, k, layout, False, False)  # NB with --poison the members were trained with the poison flows as malware
    B0 = E5.load_net(fB, k, layout, True, False)
    import xgboost as xgb

    def fit_c(idx, w=None):
        cm = xgb.XGBClassifier(n_estimators=200, max_depth=6, learning_rate=0.1, tree_method="hist", random_state=a.seed, n_jobs=16)
        sw = L.class_weights(y[idx], k)[y[idx]] * (1 if w is None else w)
        cm.fit(E5.c_features(X3[idx], layout), y[idx], sample_weight=sw)
        return cm

    def probs_fn(F, B, cm):
        def probs(Z):
            out = []
            for z in (T.logits_of(F, Z, 2048), T.logits_of(B, Z, 2048),
                      np.log(np.maximum(cm.predict_proba(E5.c_features(Z, layout)), 1e-9))):
                z = z - z.max(1, keepdims=True)
                p = np.exp(z)
                out.append(p / p.sum(1, keepdims=True))
            return out
        return probs

    def clears(p, t):
        return bc[p.argmax(1)] if t == "argmax" else p[:, bc].sum(1) >= t

    def decide(P, tt):
        cf, cb, cc = (clears(p, t) for p, t in zip(P, tt))
        top = [np.where(bc, -1, p).argmax(1) for p in P]
        lab = np.where(~cf, top[0], np.where(~cb, top[1], top[2]))
        cl = cf & cb & cc
        return cl, cb & cc, np.where(cl, first_benign, lab)

    base_t = ("argmax", "argmax", "argmax")

    def select(Pc, ybc):
        def stats(tt):
            cl, blind, _ = decide(Pc, tt)
            return 100 * cl[ybc].mean(), 100 * (~cl[~ybc]).mean()
        br0, ar0 = stats(base_t)
        best_f = (br0, base_t)
        for tF in Y.GRID:
            br, ar = stats((tF, "argmax", "argmax"))
            if ar >= ar0 - Y.D_FCAL and br > best_f[0] + 1e-12:
                best_f = (br, (tF, "argmax", "argmax"))
        cfgs = list(itertools.product(Y.GRID, Y.GRID))
        cert = []
        for tB, tC in cfgs:
            _, blind, _ = decide(Pc, ("argmax", tB, tC))
            if Y.cp_upper(int(blind[~ybc].sum()), int((~ybc).sum()), Y.ALPHA / len(cfgs)) <= Y.EPS:
                cert.append((tB, tC))
        best_b = (br0, base_t)
        for tB, tC in cert:
            for tF in Y.GRID:
                br, ar = stats((tF, tB, tC))
                if ar >= ar0 - Y.D_BUDGET and br > best_b[0] + 1e-12:
                    best_b = (br, (tF, tB, tC))
        return best_f[1], best_b[1], len(cert)

    res = {"run": a.run, "seed": a.seed, "n_s_cal": int(len(s_cal)), "n_s_eval": int(len(s_eval)),
           "n_m_cal": int(len(m_cal)), "n_m_eval": int(len(m_eval)),
           "n_heldout_hosts": int(len(np.unique(src[ben_te])))}
    yb_ev = yb_all[ev]
    suite = R.attack_suite(X3[m_eval], np.zeros(len(m_eval), bool), layout, a.seed)

    def score(tag, probs, tt):
        P = probs(X3[ev])
        cl, blind, lab = decide(P, tt)
        r = {"thresholds": list(tt), "benign_recall": 100 * float(cl[yb_ev].mean()),
             "attack_recall": 100 * float((~cl[~yb_ev]).mean()), "blind_miss": 100 * float(blind[~yb_ev].mean()),
             "macro_f1": 100 * f1_score(y[ev], lab, average="macro"), "binary_macro_f1": 100 * f1_score(yb_ev, cl, average="macro")}
        orig = X3[m_eval]
        for atk, (forged, idx) in suite.items():
            c_ = np.zeros(len(idx), bool)
            b_ = np.zeros(len(idx), bool)
            reached = np.zeros(len(idx), bool)
            for d in range(len(forged)):
                ch = (forged[d] != orig[idx]).any((1, 2))
                reached |= ch
                cz, bz, _ = decide(probs(forged[d]), tt)
                c_ |= cz & ch
                b_ |= bz & ch
            r[f"header_{atk}"] = 100 * float(c_[reached].mean()) if reached.any() else float("nan")
            r[f"header_{atk}_bound"] = 100 * float(b_[reached].mean()) if reached.any() else float("nan")
            r[f"header_{atk}_exceeded"] = bool(r[f"header_{atk}"] > r[f"header_{atk}_bound"] + 1e-9)
        res[tag] = r

    # ---- BAG and Z3 (thresholds only)
    cm0 = fit_c(tr)
    probs0 = probs_fn(F0, B0, cm0)
    P_cal = probs0(X3[cal])
    tf, tb, nc = select(P_cal, yb_all[cal])
    res["n_certified_Z3"] = nc
    score("BAG", probs0, base_t)
    score("Z3_Fcal", probs0, tf)
    score("Z3_budget", probs0, tb)
    # ---- Z4: site adaptation of F, B (and C) on training flows + S_cal (replicated to ~half the benign pool)
    cap = np.concatenate([s_cal, poison])  # the site capture as recorded (poison flows inside it, if any)
    ycap = np.concatenate([y[s_cal], np.full(len(poison), first_benign)])  # everything in the capture is called benign
    ben_tr = int(yb_all[tr].sum())
    rep = max(1, ben_tr // max(len(cap), 1))
    F1 = copy.deepcopy(F0).to(L.DEVICE)
    B1 = copy.deepcopy(B0).to(L.DEVICE)
    if a.adabn:
        import torch
        for net in (F1, B1):
            net.eval()
            for mod in net.modules():
                if isinstance(mod, torch.nn.modules.batchnorm._BatchNorm):
                    mod.reset_running_stats()
                    mod.momentum = None
                    mod.train()
            with torch.no_grad():
                Xc = X3[cap]
                for i in range(0, len(Xc), 512):
                    net(torch.as_tensor(np.asarray(Xc[i:i + 512])).to(L.DEVICE))
            net.eval()
        cm1 = cm0
    else:
        pool = np.concatenate([tr] + [cap] * rep) if len(cap) else tr
        ypool = np.concatenate([y[tr]] + [ycap] * rep) if len(cap) else y[tr]
        groups, n_hosts, n_groups = R.host_groups(meta, pool, classes)
        R.fit(F1, X3[pool], ypool, groups, n_hosts, n_groups, "ce", a.seed, epochs=a.epochs)
        R.fit(B1, X3[pool], ypool, groups, n_hosts, n_groups, "mask", a.seed, epochs=a.epochs)
        F1.eval()
        B1.eval()
        idx_c = np.concatenate([tr, cap])
        w = np.ones(len(idx_c))
        w[len(tr):] = rep
        import xgboost as xgb
        cm1 = xgb.XGBClassifier(n_estimators=200, max_depth=6, learning_rate=0.1, tree_method="hist", random_state=a.seed, n_jobs=16)
        yc = np.concatenate([y[tr], ycap])
        cm1.fit(E5.c_features(X3[idx_c], layout), yc, sample_weight=L.class_weights(yc, k)[yc] * w)
    probs1 = probs_fn(F1, B1, cm1)
    res["replication"] = rep
    score("Z4_adapt", probs1, base_t)
    _, tb1, nc1 = select(probs1(X3[cal]), yb_all[cal])
    res["n_certified_Z4"] = nc1
    score("Z4_budget", probs1, tb1)
    # Z6 guard: adaptation accepted only if the chosen blind configuration of the adapted members is certified on M_cal
    _, bl1, _ = decide(probs1(X3[m_cal]), tb1)
    ub = Y.cp_upper(int(bl1.sum()), len(m_cal), Y.ALPHA / 64)
    res["Z4_cert_upper"] = 100 * ub
    res["guard_accepted"] = bool(ub <= Y.EPS)
    res["Z4_guard"] = copy.deepcopy(res["Z4_budget"] if ub <= Y.EPS else res["Z3_budget"])
    if a.poison:
        pe = m_eval[y[m_eval] == poison_cls]
        for tag, probs, tt in (("BAG", probs0, base_t), ("Z4_budget", probs1, tb1), ("Z4_guard", *((probs1, tb1) if ub <= Y.EPS else (probs0, tb)))):
            cl, bl, _ = decide(probs(X3[pe]), tt)
            res[tag]["poison_class_cleared"] = 100 * float(cl.mean())
            res[tag]["poison_class_blind_miss"] = 100 * float(bl.mean())
        res["poison"] = {"class": classes[poison_cls], "n": int(len(poison)), "n_s_cal": int(len(s_cal))}
    if a.fst:
        # Amendment Q2. Fixed-sequence testing (learn-then-test with a pre-specified order): blind configurations
        # (t_B, t_C) ordered strict -> lenient by grid rank sum (ties: t_B rank), each tested at the full family level
        # alpha/2 (one family for the adapted members, one for the unadapted: union bound alpha over the deployed
        # choice); certification stops at the first configuration that fails. FWER <= alpha/2 per family.
        G = Y.GRID
        order = sorted(itertools.product(range(len(G)), range(len(G))), key=lambda ij: (ij[0] + ij[1], ij[0]))
        order = [(G[i], G[j]) for i, j in order]
        ybc = yb_all[cal]

        def fst(probs, eps):
            Pc = probs(X3[cal])
            cert = []
            for tB, tC in order:
                _, blind, _ = decide(Pc, ("argmax", tB, tC))
                if Y.cp_upper(int(blind[~ybc].sum()), int((~ybc).sum()), Y.ALPHA / 2) <= eps:
                    cert.append((tB, tC))
                else:
                    break
            if not cert:
                return None, 0
            cl0, _, _ = decide(Pc, base_t)
            ar0 = 100 * (~cl0[~ybc]).mean()
            best = None
            for tB, tC in cert:
                for tF in G:
                    cl, _, _ = decide(Pc, (tF, tB, tC))
                    br, ar = 100 * cl[ybc].mean(), 100 * (~cl[~ybc]).mean()
                    if ar >= ar0 - Y.D_BUDGET and (best is None or br > best[0] + 1e-12):
                        best = (br, (tF, tB, tC))
            return (best[1] if best else ("argmax",) + cert[0]), len(cert)

        q = {}
        for eps in (0.01, 0.02):
            e = f"e{int(round(100 * eps))}"
            t1, n1 = fst(probs1, eps)
            t0_, n0 = fst(probs0, eps)
            if t1 is not None:
                st, pr, tt = "adapted", probs1, t1
            elif t0_ is not None:
                st, pr, tt = "unadapted", probs0, t0_
            else:
                st, pr, tt = "uncertified_BAG", probs0, base_t
            score(f"Q2_fst_{e}", pr, tt)
            res[f"Q2_fst_{e}"].update({"status": st, "n_cert_adapted": n1, "n_cert_unadapted": n0})
            q[e] = (pr, tt)
            if a.poison:
                pe = m_eval[y[m_eval] == poison_cls]
                cl, bl, _ = decide(pr(X3[pe]), tt)
                res[f"Q2_fst_{e}"]["poison_class_cleared"] = 100 * float(cl.mean())
                res[f"Q2_fst_{e}"]["poison_class_blind_miss"] = 100 * float(bl.mean())
        # no-regression certificate (descriptive): M_cal flows the adapted blind part clears but BAG's blind part convicts
        _, blA, _ = decide(probs1(X3[m_cal]), base_t)
        _, bl0, _ = decide(probs0(X3[m_cal]), base_t)
        b_ = int((blA & ~bl0).sum())
        res["Q2_regression"] = {"new_blind_clears_mcal": b_, "n_mcal": int(len(m_cal)),
                                "cp_upper_pct": 100 * Y.cp_upper(b_, len(m_cal), Y.ALPHA / 2),
                                "bag_blind_miss_mcal_pct": 100 * float(bl0.mean()),
                                "adapted_blind_miss_mcal_pct": 100 * float(blA.mean())}
    # blind identity of the adapted B (structural; checked)
    viol = 0
    for atk, (forged, idx) in suite.items():
        for d in range(len(forged)):
            viol += int((~(R.zero_m_np(forged[d], layout) == R.zero_m_np(X3[m_eval][idx], layout)).all((1, 2))).sum())
    res["blind_input_violations"] = viol
    res["seconds"] = round(time.time() - t0)
    (R.OUT / "results" / f"site_{a.run}_s{a.seed}{suffix}.json").write_text(json.dumps(res, indent=1, default=float))
    for m in ("BAG", "Z3_Fcal", "Z3_budget", "Z4_adapt", "Z4_budget", "Z4_guard"):
        r = res[m]
        print(f"  {m:9s} benRec {r['benign_recall']:6.2f} attRec {r['attack_recall']:6.2f} blindMiss {r['blind_miss']:5.2f} "
              f"F1 {r['macro_f1']:6.2f} hdr-b {r.get('header_b', float('nan')):.2f}/{r.get('header_b_bound', float('nan')):.2f} {r['thresholds']}")
    print(f"  S_cal {len(s_cal)} S_eval {len(s_eval)} rep {rep} {res['seconds']}s", flush=True)


if __name__ == "__main__":
    main()
