"""Learned-fusion baseline: why not learn how to combine F, B and C?

A logistic regression on the three members' benign probabilities replaces the AND rule. It is fitted on one half of the
clean test flows and evaluated on the other half, clean and under header forgery (best of 8 donor mimicry draws).
Reported: benign recall and malware cleared (clean), and malware cleared after forgery, for the learned fusion, for BAG
and for F alone. Output: results/q_fusion_<run>_s<seed>.json
"""
import argparse
import json
import time

import numpy as np

import x_ext as X
from x_ext import E5, R, T, L

MM = R.MM
DRAWS = 8


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--seed", type=int, default=6)
    a = ap.parse_args()
    t0 = time.time()
    layout = R.LAYOUT.get(a.run, "ip")
    if layout != "ip":
        raise SystemExit("ip layouts only")
    meta, Xall = R.load(a.run)
    classes = sorted(meta["class"].unique())
    k = len(classes)
    bc = np.isin(classes, list(R.BENIGN))
    y = meta["class"].map({c: i for i, c in enumerate(classes)}).to_numpy()
    tr, te = R.split(meta, "random", a.seed)
    X3 = np.asarray(Xall).reshape(len(Xall), 5, 320)
    Xte, yb = X3[te], bc[y[te]]
    md = R.OUT / "models"
    F = E5.load_net(md / f"{a.run}_random_mobilenetv2_ce_s{a.seed}.pt", k, layout, False, False)
    B = E5.load_net(md / f"{a.run}_random_mobilenetv2_mask_s{a.seed}.pt", k, layout, True, False)
    import xgboost as xgb
    cm = xgb.XGBClassifier(n_estimators=200, max_depth=6, learning_rate=0.1, tree_method="hist", random_state=a.seed, n_jobs=16)
    cm.fit(E5.c_features(X3[tr], layout), y[tr], sample_weight=L.class_weights(y[tr], k)[y[tr]])

    def soft(z):
        z = z - z.max(1, keepdims=True)
        p = np.exp(z)
        return p / p.sum(1, keepdims=True)

    def feats(Z):
        pf = soft(T.logits_of(F, Z, 512))[:, bc].sum(1)
        pb = soft(T.logits_of(B, Z, 512))[:, bc].sum(1)
        pc = cm.predict_proba(E5.c_features(Z, layout))[:, bc].sum(1)
        lg = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
        return np.stack([lg(pf), lg(pb), lg(pc)], 1), (pf > .5, pb > .5, pc > .5)

    rng = np.random.default_rng(2000 + a.seed)
    fit = np.zeros(len(Xte), bool)
    for flag in (True, False):
        idx = rng.permutation(np.flatnonzero(yb == flag))
        fit[idx[: len(idx) // 2]] = True
    from sklearn.linear_model import LogisticRegression
    Zf, _ = feats(Xte[fit])
    lr = LogisticRegression(C=10.0, class_weight="balanced", max_iter=1000).fit(Zf, yb[fit])
    ev = ~fit
    Xe, ybe = Xte[ev], yb[ev]
    Ze, (cf, cb, cc) = feats(Xe)
    fused = lr.predict(Ze)
    res = {"run": a.run, "seed": a.seed, "coef": lr.coef_[0].tolist(),
           "clean": {"benign_recall_fusion": 100 * float(fused[ybe].mean()), "benign_recall_BAG": 100 * float((cf & cb & cc)[ybe].mean()),
                     "malware_cleared_fusion": 100 * float(fused[~ybe].mean()), "malware_cleared_BAG": 100 * float((cf & cb & cc)[~ybe].mean())}}
    mal = np.flatnonzero(~ybe)
    sample = rng.permutation(mal)[:R.SAMPLE]
    donors = Xe[ybe]
    Xs = Xe[sample]
    cl = np.zeros((3, len(sample)), bool)
    reached = np.zeros(len(sample), bool)
    for d in range(DRAWS):
        r2 = np.random.default_rng(300 + d)
        chosen = MM.choose_donors(Xs, donors, r2)
        Z = MM.apply_mimicry(Xs, donors, chosen, MM.STACK)
        ok = chosen >= 0
        reached |= ok
        Zz, (f1, b1, c1) = feats(Z)
        for j, v in enumerate((lr.predict(Zz), f1 & b1 & c1, f1)):
            cl[j] |= v.astype(bool) & ok
    res["forged"] = {"reached": int(reached.sum()),
                     "fusion": 100 * float(cl[0][reached].mean()), "BAG": 100 * float(cl[1][reached].mean()), "F": 100 * float(cl[2][reached].mean())}
    print(a.run, res["clean"], res["forged"], flush=True)
    res["seconds"] = round(time.time() - t0)
    (R.OUT / "results" / f"q_fusion_{a.run}_s{a.seed}.json").write_text(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
