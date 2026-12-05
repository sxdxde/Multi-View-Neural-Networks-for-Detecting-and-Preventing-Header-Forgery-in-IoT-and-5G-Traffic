"""Extension Y (PREREG 'Extension Y', 2026-11-23): cutting BAG's false alarms without loosening the blind bound.

One run x seed x member family -> results/y_<run>_s<seed>_<members>.json. Members: 'base' (run.py ce F + mask B),
'gatef' (run.py gatef F trained against the frozen mask B + the same mask B). C: XGBoost on length features (as x_ext).

Each member clears a flow when its P(benign) >= t (t = 'argmax': its top class is benign). Thresholds are chosen on a
calibration half of the test flows and applied to the other half (2-fold cross-fit, stratified by class), so no flow
is scored with thresholds that saw it.
  BAG    : all argmax (reference).
  Fcal   : (Y2a) only F's threshold moves; B and C stay argmax, so the blind pipeline and its bound are untouched.
           Max calibration benign recall s.t. calibration attack recall >= BAG's - 0.1 pt.
  budget : (Y2b) (t_F, t_B, t_C) on the grid; max calibration benign recall s.t. attack recall >= BAG's - 0.5 pt and
           the blind pipeline's miss rate on calibration malware is certified <= EPS (Clopper-Pearson upper bound,
           alpha 0.05 Bonferroni over the blind configurations; learn-then-test). Baseline always allowed.
Header attacks (a, b, m as run.py) are scored per flow with that flow's fold thresholds: forged-acquittal rate of each
method vs its own blind bound (blind clear rate on the reached flows), exceedances counted.

  python code/bi/yfa.py --run mcfp --seed 6 --members base
"""
import argparse
import itertools
import json
import time

import numpy as np
from scipy.stats import beta as Beta
from sklearn.metrics import f1_score

import x_ext as X
from x_ext import E5, R, T, L

GRID = ["argmax", 0.4, 0.3, 0.2, 0.1, 0.05, 0.02, 0.01]
EPS = 0.01
ALPHA = 0.05
D_FCAL, D_BUDGET = 0.1, 0.5  # allowed attack-recall drop (pt) on calibration


def members(run, seed, fam):
    if fam == "gatef":
        return (R.OUT / "models" / f"{run}_random_mobilenetv2_gatef_s{seed}.pt",
                R.OUT / "models" / f"{run}_random_mobilenetv2_mask_s{seed}.pt", False)
    return X.members(run, seed, fam)


def cp_upper(k, n, alpha):
    return 1.0 if n == 0 else (1.0 if k >= n else float(Beta.ppf(1 - alpha, k + 1, n - k)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--seed", type=int, default=6)
    ap.add_argument("--members", default="base", choices=["base", "gatef"])
    a = ap.parse_args()
    t0 = time.time()
    layout = R.LAYOUT.get(a.run, "ip")
    meta, Xall = R.load(a.run)
    classes = sorted(meta["class"].unique())
    k = len(classes)
    bc = np.isin(classes, list(R.BENIGN))
    first_benign = int(np.flatnonzero(bc)[0])
    y = meta["class"].map({c: i for i, c in enumerate(classes)}).to_numpy()
    tr, te = R.split(meta, "random", a.seed)
    X3 = np.asarray(Xall).reshape(len(Xall), 5, 320)
    Xte, yte = X3[te], y[te]
    yb = bc[yte]
    fF, fB, old = members(a.run, a.seed, a.members)
    for f in (fF, fB):
        if not f.exists():
            raise SystemExit(f"missing member weights {f}")
    F = E5.load_net(fF, k, layout, False, old)
    B = E5.load_net(fB, k, layout, True, old)
    import xgboost as xgb
    cm = xgb.XGBClassifier(n_estimators=200, max_depth=6, learning_rate=0.1, tree_method="hist", random_state=a.seed,
                           n_jobs=16)
    cm.fit(E5.c_features(X3[tr], layout), y[tr], sample_weight=L.class_weights(y[tr], k)[y[tr]])

    def probs(Z):
        out = []
        for z in (T.logits_of(F, Z, 2048), T.logits_of(B, Z, 2048),
                  np.log(np.maximum(cm.predict_proba(E5.c_features(Z, layout)), 1e-9))):
            z = z - z.max(1, keepdims=True)
            p = np.exp(z)
            p /= p.sum(1, keepdims=True)
            out.append(p)
        return out  # [F, B, C] each [n, k]

    def clears(p, t):
        return bc[p.argmax(1)] if t == "argmax" else p[:, bc].sum(1) >= t

    def decide(P, tt):
        cf, cb, cc = (clears(p, t) for p, t in zip(P, tt))
        return cf & cb & cc, cb & cc, (cf, cb, cc)

    def label(P, tt):
        cl, _, (cf, cb, cc) = decide(P, tt)
        top = [np.where(bc, -1, p).argmax(1) for p in P]
        pred = np.where(~cf, top[0], np.where(~cb, top[1], top[2]))
        return np.where(cl, first_benign, pred)

    P = probs(Xte)
    # ---- 2-fold cross-fit, stratified by class
    rng = np.random.default_rng(7000 + a.seed)
    fold = np.zeros(len(te), int)
    for c in np.unique(yte):
        idx = rng.permutation(np.flatnonzero(yte == c))
        fold[idx[1::2]] = 1
    base_t = ("argmax", "argmax", "argmax")
    blind_cfgs = list(itertools.product(GRID, GRID))
    chosen = {}
    for f in (0, 1):
        cal = fold != f
        Pc = [p[cal] for p in P]
        ybc = yb[cal]

        def stats(tt):
            cl, blind, _ = decide(Pc, tt)
            return (100 * cl[ybc].mean(), 100 * (~cl[~ybc]).mean(), int(blind[~ybc].sum()), int((~ybc).sum()))
        br0, ar0, _, _ = stats(base_t)
        # Fcal
        best = (br0, base_t)
        for tF in GRID:
            tt = (tF, "argmax", "argmax")
            br, ar, _, _ = stats(tt)
            if ar >= ar0 - D_FCAL and br > best[0] + 1e-12:
                best = (br, tt)
        chosen[("Fcal", f)] = best[1]
        # budget: certify blind configs first (learn then test)
        cert = []
        for tB, tC in blind_cfgs:
            _, blind, _ = decide(Pc, ("argmax", tB, tC))
            kk, n = int(blind[~ybc].sum()), int((~ybc).sum())
            if cp_upper(kk, n, ALPHA / len(blind_cfgs)) <= EPS:
                cert.append((tB, tC))
        best = (br0, base_t)
        for tB, tC in cert:
            for tF in GRID:
                tt = (tF, tB, tC)
                br, ar, _, _ = stats(tt)
                if ar >= ar0 - D_BUDGET and br > best[0] + 1e-12:
                    best = (br, tt)
        chosen[("budget", f)] = best[1]
        chosen[("n_certified", f)] = len(cert)
    methods = ["BAG", "Fcal", "budget"]

    def per_flow(Pz, m, folds):
        """clear decision and blind decision for flows whose folds are given, with each flow's own fold thresholds."""
        cl = np.zeros(len(folds), bool)
        bl = np.zeros(len(folds), bool)
        lab = np.zeros(len(folds), int)
        for f in (0, 1):
            s = folds == f
            tt = base_t if m == "BAG" else chosen[(m, f)]
            Ps = [p[s] for p in Pz]
            c, b, _ = decide(Ps, tt)
            cl[s], bl[s], lab[s] = c, b, label(Ps, tt)
        return cl, bl, lab

    res = {"run": a.run, "seed": a.seed, "members": a.members, "layout": layout, "eps": EPS, "grid": GRID,
           "weights": [str(fF), str(fB)], "n_test": int(len(te)),
           "chosen": {f"{m}_fold{f}": list(chosen[(m, f)]) for m in ("Fcal", "budget") for f in (0, 1)},
           "n_certified_blind_cfgs": [chosen[("n_certified", 0)], chosen[("n_certified", 1)]],
           "n_blind_cfgs": len(blind_cfgs)}
    blind_base = None
    for m in methods:
        cl, bl, lab = per_flow(P, m, fold)
        r = {"benign_recall": 100 * float(cl[yb].mean()), "attack_recall": 100 * float((~cl[~yb]).mean()),
             "blind_miss": 100 * float(bl[~yb].mean()),
             "macro_f1": 100 * f1_score(yte, lab, average="macro"),
             "binary_macro_f1": 100 * f1_score(yb, cl, average="macro"),
             "blind_miss_per_fold": [100 * float(bl[(fold == f) & ~yb].mean()) for f in (0, 1)]}
        if m == "BAG":
            blind_base = bl
        else:
            r["blind_decisions_changed"] = int((bl != blind_base).sum())
        res[m] = r
    # members alone (argmax), for reference
    for n_, p in zip("FBC", P):
        c = bc[p.argmax(1)]
        res[n_] = {"benign_recall": 100 * float(c[yb].mean()), "attack_recall": 100 * float((~c[~yb]).mean())}
    # ---- header attacks (T_H)
    suite = R.attack_suite(Xte, yb, layout, a.seed)
    for atk, (forged, idx) in suite.items():
        orig = Xte[idx]
        cl = {m: np.zeros(len(idx), bool) for m in methods}
        bl = {m: np.zeros(len(idx), bool) for m in methods}
        reached = np.zeros(len(idx), bool)
        viol = 0
        for d in range(len(forged)):
            Z = forged[d]
            ch = (Z != orig).any((1, 2))
            reached |= ch
            viol += int((~(R.zero_m_np(Z, layout) == R.zero_m_np(orig, layout)).all((1, 2))).sum())
            Pz = probs(Z)
            for m in methods:
                c, b, _ = per_flow(Pz, m, fold[idx])
                cl[m] |= c & ch
                bl[m] |= b & ch
        r = {"n_reached": int(reached.sum()), "blind_input_violations": viol}
        for m in methods:
            r[m] = 100 * float(cl[m][reached].mean()) if reached.any() else float("nan")
            r[m + "_bound"] = 100 * float(bl[m][reached].mean()) if reached.any() else float("nan")
            r[m + "_exceeded"] = bool(r[m] > r[m + "_bound"] + 1e-9)
        res[f"header_{atk}"] = r
    res["seconds"] = round(time.time() - t0)
    (R.OUT / "results" / f"y_{a.run}_s{a.seed}_{a.members}.json").write_text(json.dumps(res, indent=1, default=float))
    for m in methods:
        print(f"  {m:7s} benRec {res[m]['benign_recall']:6.2f} attRec {res[m]['attack_recall']:6.2f} "
              f"blindMiss {res[m]['blind_miss']:5.2f} F1 {res[m]['macro_f1']:6.2f} "
              + " ".join(f"{atk}:{res['header_' + atk][m]:.2f}/{res['header_' + atk][m + '_bound']:.2f}" for atk in suite))
    print("  chosen", res["chosen"], "certified", res["n_certified_blind_cfgs"], f"{res['seconds']}s", flush=True)


if __name__ == "__main__":
    main()
