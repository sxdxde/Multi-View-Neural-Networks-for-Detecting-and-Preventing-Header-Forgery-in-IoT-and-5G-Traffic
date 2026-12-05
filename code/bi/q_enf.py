"""Amendment E1: evidence-graded enforcement on top of BAG (the response layer).

BAG convicts a flow when any member says malware. Not all convictions carry the same evidence. A flow whose conviction
comes from the BLIND members (B and C, which never read the mutable bytes M) keeps that conviction under every T_H
rewrite, because z(x) and l(x) do not change. A conviction that comes only from F can be induced or removed by header
values. Graded enforcement therefore acts in three levels:
  ALLOW     BAG clears the flow.
  BLOCK     blind score s = min(P_B(malware), P_C(malware)) >= tau  (blind-only evidence; invariant under T_H)
  RESTRICT  convicted by BAG but not blocked (rate-limit, mirror, re-evaluate on later packets)
tau is certified per cross-fit fold: the most lenient tau on a strict-to-lenient grid whose false-block rate on benign
calibration flows has a one-sided Clopper-Pearson upper bound <= DELTA (1%) at alpha 0.05 (fixed-sequence testing).
Baseline ("drop-in"): block every BAG conviction. Reported on the clean test fold and under header forgery a/b/m:
  malware blocked / restricted / allowed, benign blocked / restricted, and the share of FORGED malware that stays blocked
  (blind BLOCK vs. F-only blocking vs. drop-in BAG).

  python code/bi/q_enf.py --run iot23 --seed 6   -> results/q_enf_<run>_s<seed>.json
"""
import argparse
import json
import time

import numpy as np

import x_ext as X
from x_ext import E5, R, T, L
import yfa as Y

TAUS = [0.999, 0.99, 0.98, 0.95, 0.9, 0.8, 0.7, 0.6, 0.5]
DELTA = 0.01


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--seed", type=int, default=6)
    a = ap.parse_args()
    t0 = time.time()
    layout = R.LAYOUT.get(a.run, "ip")
    meta, Xall = R.load(a.run)
    classes = sorted(meta["class"].unique())
    k = len(classes)
    bc = np.isin(classes, list(R.BENIGN))
    y = meta["class"].map({c: i for i, c in enumerate(classes)}).to_numpy()
    tr, te = R.split(meta, "random", a.seed)
    X3 = np.asarray(Xall).reshape(len(Xall), 5, 320)
    Xte, yte = X3[te], y[te]
    yb = bc[yte]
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

    def verdicts(Z):
        pF = soft(T.logits_of(F, Z, 2048)); pB = soft(T.logits_of(B, Z, 2048)); pC = cm.predict_proba(E5.c_features(Z, layout))
        cf, cb, cc = (bc[p.argmax(1)] for p in (pF, pB, pC))
        s = np.minimum(1 - pB[:, bc].sum(1), 1 - pC[:, bc].sum(1))
        return {"bag_clear": cf & cb & cc, "f_clear": cf, "s": s}

    V = verdicts(Xte)
    rng = np.random.default_rng(7100 + a.seed)
    fold = np.zeros(len(te), int)
    for c in np.unique(yte):
        idx = rng.permutation(np.flatnonzero(yte == c)); fold[idx[1::2]] = 1
    tau = {}
    for f in (0, 1):
        cal = (fold != f) & yb
        t_ok = None
        for t in TAUS:
            blocked = int((V["s"][cal] >= t).sum())
            if Y.cp_upper(blocked, int(cal.sum()), Y.ALPHA) <= DELTA:
                t_ok = t
            else:
                break
        tau[f] = t_ok if t_ok is not None else 1.01  # nothing certifies: never hard-block

    def levels(Vx, folds):
        t = np.array([tau[f] for f in folds])
        block = Vx["s"] >= t  # blind-only evidence blocks even if F clears (F cannot veto a blind conviction)

        restrict = (~Vx["bag_clear"]) & (~block)
        allow = Vx["bag_clear"] & (~block)
        return block, restrict, allow

    res = {"run": a.run, "seed": a.seed, "tau": [tau[0], tau[1]], "n_test": int(len(te)), "delta": DELTA}
    blk, rst, alw = levels(V, fold)
    res["clean"] = {"malware_blocked": 100 * float(blk[~yb].mean()), "malware_restricted": 100 * float(rst[~yb].mean()),
                    "malware_allowed": 100 * float(alw[~yb].mean()), "benign_blocked": 100 * float(blk[yb].mean()),
                    "benign_restricted": 100 * float(rst[yb].mean()), "benign_allowed": 100 * float(alw[yb].mean()),
                    "dropin_benign_blocked": 100 * float((~V["bag_clear"])[yb].mean()),
                    "dropin_malware_blocked": 100 * float((~V["bag_clear"])[~yb].mean()),
                    "F_only_malware_blocked": 100 * float((~V["f_clear"])[~yb].mean()),
                    "F_only_benign_blocked": 100 * float((~V["f_clear"])[yb].mean())}
    suite = R.attack_suite(Xte, yb, layout, a.seed)
    for atk, (forged, idx) in suite.items():
        orig = Xte[idx]
        n = len(idx)
        reached = np.zeros(n, bool)
        # attacker succeeds against a policy if ANY draw makes the flow unblocked: track "blocked in every draw"
        blk_all = np.ones(n, bool); bag_all = np.ones(n, bool); f_all = np.ones(n, bool)
        for d in range(len(forged)):
            Z = forged[d]
            ch = (Z != orig).any((1, 2))
            reached |= ch
            Vz = verdicts(Z)
            b_, _, _ = levels(Vz, fold[idx])
            blk_all &= np.where(ch, b_, True)
            bag_all &= np.where(ch, ~Vz["bag_clear"], True)
            f_all &= np.where(ch, ~Vz["f_clear"], True)
        r = {"n_reached": int(reached.sum())}
        if reached.any():
            r["blind_BLOCK_stays_blocked"] = 100 * float(blk_all[reached].mean())
            r["blind_BLOCK_clean_blocked"] = 100 * float(blk[idx][reached].mean())
            r["dropin_BAG_stays_blocked"] = 100 * float(bag_all[reached].mean())
            r["F_only_stays_blocked"] = 100 * float(f_all[reached].mean())
        res[f"header_{atk}"] = r
    res["seconds"] = round(time.time() - t0)
    (R.OUT / "results" / f"q_enf_{a.run}_s{a.seed}.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps({"tau": res["tau"], "clean": res["clean"]}, default=float))


if __name__ == "__main__":
    main()
