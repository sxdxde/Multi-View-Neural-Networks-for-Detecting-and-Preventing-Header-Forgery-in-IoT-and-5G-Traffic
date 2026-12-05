"""Amendment A2 (reviewer risk 4): published-style 5G / in-network detectors on header fields, run on our data.

  HDR-DT : depth-limited decision tree on the 80 header bytes of the first 3 packets (P4 UPF IDS style: a tree over
           header fields, switch-implementable), class-weighted.
  HDR-RF : random forest (50 trees, depth 12) on the same bytes (IIsy / Flowrest style).
  OCC    : one-class isolation forest trained on BENIGN training flows only, header bytes of packets 1-3 (SAGE-5GC style
           anomaly detector); threshold = 5th percentile of benign training scores.
Each detector's 'clear' = predicted benign. Reported: clean benign recall / attack recall / binary macro-F1 on the random
test split, and clearance of forged malware under attacks a, b, m of run.py (T_H), best of the draws, as for F and BAG.

  python code/bi/q_comp.py --run iot23 --seed 6   -> results/q_comp_<run>_s<seed>.json
"""
import argparse
import json
import time

import numpy as np
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.metrics import f1_score
from sklearn.tree import DecisionTreeClassifier

import x_ext as X
from x_ext import R


def hdr(Z):
    Z = np.asarray(Z).reshape(len(Z), 5, 320)
    return Z[:, :3, :80].reshape(len(Z), -1).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--seed", type=int, default=6)
    a = ap.parse_args()
    t0 = time.time()
    layout = R.LAYOUT.get(a.run, "ip")
    meta, Xall = R.load(a.run)
    classes = sorted(meta["class"].unique())
    bc = np.isin(classes, list(R.BENIGN))
    y = meta["class"].map({c: i for i, c in enumerate(classes)}).to_numpy()
    tr, te = R.split(meta, "random", a.seed)
    X3 = np.asarray(Xall).reshape(len(Xall), 5, 320)
    rng = np.random.default_rng(a.seed)
    sub = rng.permutation(tr)[:150000]
    ytr_b = bc[y[sub]]
    Xtr = hdr(X3[sub])
    Xte, yb = X3[te], bc[y[te]]
    models = {}
    models["HDR-DT"] = DecisionTreeClassifier(max_depth=12, class_weight="balanced", random_state=a.seed).fit(Xtr, ytr_b)
    models["HDR-RF"] = RandomForestClassifier(n_estimators=50, max_depth=12, class_weight="balanced", n_jobs=16, random_state=a.seed).fit(Xtr, ytr_b)
    iso = IsolationForest(n_estimators=100, random_state=a.seed, n_jobs=16).fit(Xtr[ytr_b][:50000])
    thr = np.percentile(iso.score_samples(Xtr[ytr_b][:50000]), 5)
    pred = {"HDR-DT": lambda Z: models["HDR-DT"].predict(hdr(Z)).astype(bool),
            "HDR-RF": lambda Z: models["HDR-RF"].predict(hdr(Z)).astype(bool),
            "OCC": lambda Z: iso.score_samples(hdr(Z)) >= thr}
    res = {"run": a.run, "seed": a.seed, "n_test": int(len(te))}
    for m, f in pred.items():
        cl = f(Xte)
        res[m] = {"benign_recall": 100 * float(cl[yb].mean()), "attack_recall": 100 * float((~cl[~yb]).mean()),
                  "binary_macro_f1": 100 * f1_score(yb, cl, average="macro")}
    suite = R.attack_suite(Xte, yb, layout, a.seed)
    for atk, (forged, idx) in suite.items():
        orig = Xte[idx]
        out = {m: np.zeros(len(idx), bool) for m in pred}
        reached = np.zeros(len(idx), bool)
        for d in range(len(forged)):
            Z = forged[d]
            ch = (Z != orig).any((1, 2))
            reached |= ch
            for m, f in pred.items():
                out[m] |= f(Z) & ch
        res[f"header_{atk}"] = {m: (100 * float(out[m][reached].mean()) if reached.any() else float("nan")) for m in pred}
        res[f"header_{atk}"]["n_reached"] = int(reached.sum())
        res[f"header_{atk}"]["clean_cleared"] = {m: 100 * float(pred[m](orig).mean()) for m in pred}
    res["seconds"] = round(time.time() - t0)
    (R.OUT / "results" / f"q_comp_{a.run}_s{a.seed}.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps({k: v for k, v in res.items() if k.startswith(("HDR", "OCC", "header_a"))}, default=float), flush=True)


if __name__ == "__main__":
    main()
