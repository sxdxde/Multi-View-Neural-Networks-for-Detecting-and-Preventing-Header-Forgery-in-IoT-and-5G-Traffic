"""Amendment Q7 (W9): can host context break blind-view collisions without giving up the bound?

Context of a flow = counts over all flows in (ts - W, ts], W in {60 s, 600 s}, no labels: from its source (flows,
distinct destinations, distinct destination ports) and to its destination (flows, distinct sources). Header forgery
(T_H) and packet reshaping inside a flow (T_P) do not change them. Cx = XGBoost on C's length features + context.
The blind part becomes  (B & C) | (Cx's P(benign) >= tau): still a function of blind inputs only, so forged acquittal
stays <= the blind part's clear rate. tau is chosen per cross-fit fold by fixed-sequence testing (strict -> lenient,
alpha 0.05, Clopper-Pearson): the most lenient tau whose blind miss on calibration malware is certified <= 1%.

Split 'random' (seeds 6-8, members run.py ce / mask) and 'host' (seeds 0-2, host-split ce / mask). Context features in
these datasets can identify the capture a flow came from (captures are label-pure), so a random-split gain alone may be
a shortcut; the host split is the test that matters (PREREG Q7).

  python code/bi/q_ctx.py --run iot23 --split random --seed 6   -> results/q_ctx_<run>_<split>_s<seed>.json
"""
import argparse
import collections
import json
import time

import numpy as np
from sklearn.metrics import f1_score

import x_ext as X
from x_ext import E5, R, T, L
import yfa as Y

TAUS = [0.999, 0.995, 0.99, 0.98, 0.95, 0.9, 0.8, 0.7, 0.6, 0.5]
WS = [60.0, 600.0]


def window_feats(ts, key, val, W):
    """per flow: (#flows, #distinct val) among flows with the same key in (ts - W, ts]."""
    n = len(ts)
    nf, nd = np.zeros(n), np.zeros(n)
    order = np.lexsort((ts, key))
    start = 0
    while start < n:
        g = key[order[start]]
        end = start
        while end < n and key[order[end]] == g:
            end += 1
        idx = order[start:end]
        win, cnt = collections.deque(), collections.Counter()
        for i in idx:
            win.append(i)
            cnt[val[i]] += 1
            while ts[win[0]] <= ts[i] - W:
                o = win.popleft()
                cnt[val[o]] -= 1
                if not cnt[val[o]]:
                    del cnt[val[o]]
            nf[i], nd[i] = len(win), len(cnt)
        start = end
    return nf, nd


def context(meta):
    ts = meta["ts_first"].astype(float).to_numpy()
    src = meta["src"].astype(str).factorize()[0]
    dst = meta["dst"].astype(str).factorize()[0]
    dpt = meta["dport"].astype(str).factorize()[0]
    cols = []
    for W in WS:
        a, b = window_feats(ts, src, dst, W)
        _, c = window_feats(ts, src, dpt, W)
        d, e = window_feats(ts, dst, src, W)
        cols += [a, b, c, d, e]
    return np.log1p(np.stack(cols, 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--split", default="random", choices=["random", "host"])
    ap.add_argument("--seed", type=int, default=6)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    t0 = time.time()
    layout = R.LAYOUT.get(a.run, "ip")
    meta, Xall = R.load(a.run)
    classes = sorted(meta["class"].unique())
    k = len(classes)
    bc = np.isin(classes, list(R.BENIGN))
    first_benign = int(np.flatnonzero(bc)[0])
    y = meta["class"].map({c: i for i, c in enumerate(classes)}).to_numpy()
    tr, te = R.split(meta, a.split, a.seed)
    X3 = np.asarray(Xall).reshape(len(Xall), 5, 320)
    Xte, yte = X3[te], y[te]
    yb = bc[yte]
    md = R.OUT / "models"
    fF = md / f"{a.run}_{a.split}_mobilenetv2_ce_s{a.seed}.pt"
    fB = md / f"{a.run}_{a.split}_mobilenetv2_mask_s{a.seed}.pt"
    for f in (fF, fB):
        if not f.exists():
            raise SystemExit(f"missing {f}")
    F = E5.load_net(fF, k, layout, False, False)
    B = E5.load_net(fB, k, layout, True, False)
    import xgboost as xgb
    CF = np.asarray(E5.c_features(X3, layout), dtype=np.float64)
    CTX = context(meta)
    sw = L.class_weights(y[tr], k)[y[tr]]
    cm = xgb.XGBClassifier(n_estimators=200, max_depth=6, learning_rate=0.1, tree_method="hist", random_state=a.seed, n_jobs=16)
    cm.fit(CF[tr], y[tr], sample_weight=sw)
    cx = xgb.XGBClassifier(n_estimators=200, max_depth=6, learning_rate=0.1, tree_method="hist", random_state=a.seed, n_jobs=16)
    cx.fit(np.hstack([CF[tr], CTX[tr]]), y[tr], sample_weight=sw)
    co = xgb.XGBClassifier(n_estimators=200, max_depth=6, learning_rate=0.1, tree_method="hist", random_state=a.seed, n_jobs=16)
    co.fit(CTX[tr], y[tr], sample_weight=sw)  # context alone: shortcut probe

    def soft(z):
        z = z - z.max(1, keepdims=True)
        p = np.exp(z)
        return p / p.sum(1, keepdims=True)

    def probs(Z, rows):
        cfz = np.asarray(E5.c_features(Z, layout), dtype=np.float64)
        return {"F": soft(T.logits_of(F, Z, 2048)), "B": soft(T.logits_of(B, Z, 2048)), "C": cm.predict_proba(cfz),
                "X": cx.predict_proba(np.hstack([cfz, CTX[rows]]))}

    def decide(P, tau):
        cf, cb, cc = (bc[P[m].argmax(1)] for m in "FBC")
        blind = cb & cc
        if tau is not None:
            blind = blind | (P["X"][:, bc].sum(1) >= tau)
        return cf & blind, blind

    P = probs(Xte, te)
    rng = np.random.default_rng(7000 + a.seed)
    fold = np.zeros(len(te), int)
    for c in np.unique(yte):
        idx = rng.permutation(np.flatnonzero(yte == c))
        fold[idx[1::2]] = 1
    chosen = {}
    for f in (0, 1):
        cal = fold != f
        Pc = {m: p[cal] for m, p in P.items()}
        mal = ~yb[cal]
        tau = None
        for t in TAUS:
            _, bl = decide(Pc, t)
            if Y.cp_upper(int(bl[mal].sum()), int(mal.sum()), Y.ALPHA) <= Y.EPS:
                tau = t
            else:
                break
        chosen[f] = tau

    def per_flow(Pz, folds, method):
        cl = np.zeros(len(folds), bool)
        bl = np.zeros(len(folds), bool)
        for f in (0, 1):
            s = folds == f
            Ps = {m: p[s] for m, p in Pz.items()}
            cl[s], bl[s] = decide(Ps, chosen[f] if method == "ctx" else None)
        return cl, bl

    res = {"run": a.run, "split": a.split, "seed": a.seed, "tau": [chosen[0], chosen[1]], "n_test": int(len(te))}
    for m in ("BAG", "ctx"):
        cl, bl = per_flow(P, fold, m)
        res[m] = {"benign_recall": 100 * float(cl[yb].mean()), "attack_recall": 100 * float((~cl[~yb]).mean()),
                  "blind_miss": 100 * float(bl[~yb].mean()), "binary_macro_f1": 100 * f1_score(yb, cl, average="macro"),
                  "blind_miss_per_fold": [100 * float(bl[(fold == f) & ~yb].mean()) for f in (0, 1)]}
    # shortcut probes: balanced accuracy (benign vs malware) of context alone, of C alone, of Cx
    from sklearn.metrics import balanced_accuracy_score
    for nm, pr in (("ctx_only", co.predict_proba(CTX[te])), ("C_only", P["C"]), ("Cx", P["X"])):
        res[f"bal_acc_{nm}"] = 100 * balanced_accuracy_score(yb, bc[pr.argmax(1)])
    # header attacks
    suite = R.attack_suite(Xte, yb, layout, a.seed)
    for atk, (forged, idx) in suite.items():
        orig = Xte[idx]
        cl = {m: np.zeros(len(idx), bool) for m in ("BAG", "ctx")}
        bl = {m: np.zeros(len(idx), bool) for m in ("BAG", "ctx")}
        reached = np.zeros(len(idx), bool)
        for d in range(len(forged)):
            Z = forged[d]
            ch = (Z != orig).any((1, 2))
            reached |= ch
            Pz = probs(Z, te[idx])
            for m in ("BAG", "ctx"):
                c_, b_ = per_flow(Pz, fold[idx], m)
                cl[m] |= c_ & ch
                bl[m] |= b_ & ch
        r = {"n_reached": int(reached.sum())}
        for m in ("BAG", "ctx"):
            r[m] = 100 * float(cl[m][reached].mean()) if reached.any() else float("nan")
            r[m + "_bound"] = 100 * float(bl[m][reached].mean()) if reached.any() else float("nan")
            r[m + "_exceeded"] = bool(r[m] > r[m + "_bound"] + 1e-9)
        res[f"header_{atk}"] = r
    res["seconds"] = round(time.time() - t0)
    (R.OUT / "results" / f"q_ctx_{a.run}_{a.split}_s{a.seed}{a.tag}.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps({m: res[m] for m in ("tau", "BAG", "ctx", "bal_acc_ctx_only", "bal_acc_C_only", "bal_acc_Cx")}, default=float))


if __name__ == "__main__":
    main()
