"""Exploratory (after Z1 scoring, 2026-11-23): why N falsely convicts benign nidd flows.

For N's benign false alarms on random-split test flows: assigned class, canonical-view collisions with malware training
flows (exact canonical image), number of canonical rows used (turns / control events), protocol.
  python code/bi/z1_diag.py --run nidd --seed 6  -> results/z1diag_<run>_s<seed>.json
"""
import argparse
import collections
import json
from pathlib import Path

import numpy as np

import x_ext as X  # noqa: F401  (paths)
from x_ext import R, L


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="nidd")
    ap.add_argument("--seed", type=int, default=6)
    a = ap.parse_args()
    meta, _ = R.load(a.run)
    classes = sorted(meta["class"].unique())
    bc = np.isin(classes, list(R.BENIGN))
    y = meta["class"].map({c: i for i, c in enumerate(classes)}).to_numpy()
    tr, te = R.split(meta, "random", a.seed)
    cz = np.load(Path(L.DATA) / f"{a.run}_canon.npz")
    CN = cz["clean"].reshape(len(meta), 5, 320)
    z = np.load(R.OUT / "logits" / f"{a.run}_random_mobilenetv2_ce_canon_s{a.seed}.npz")
    ti, lg = z["test_index"], z["clean"]
    ben = bc[y[ti]]
    fa = ben & ~bc[lg.argmax(1)]
    h = lambda i: CN[i].tobytes()
    mal_tr = collections.defaultdict(collections.Counter)
    ben_tr = collections.Counter()
    for i in tr:
        if bc[y[i]]:
            ben_tr[h(i)] += 1
        else:
            mal_tr[h(i)][classes[y[i]]] += 1
    fa_idx = ti[fa]
    coll = [i for i in fa_idx if h(i) in mal_tr]
    rows = (CN[fa_idx].any(2)).sum(1)
    rows_all = (CN[ti[ben]].any(2)).sum(1)
    kinds = collections.Counter(tuple(CN[i, :, 1].tolist()) for i in fa_idx)
    res = {"run": a.run, "seed": a.seed, "n_benign_test": int(ben.sum()), "n_fa": int(fa.sum()),
           "N_benign_recall": 100 * float(1 - fa.sum() / ben.sum()),
           "fa_assigned": dict(collections.Counter(classes[c] for c in lg[fa].argmax(1)).most_common()),
           "fa_colliding_with_malware_train_pct": 100 * len(coll) / max(1, len(fa_idx)),
           "fa_colliding_also_benign_train_pct": 100 * float(np.mean([h(i) in ben_tr for i in coll])) if coll else 0.0,
           "benign_test_colliding_pct": 100 * float(np.mean([h(i) in mal_tr for i in ti[ben]])),
           "fa_rows_hist": dict(collections.Counter(rows.tolist())), "benign_rows_hist": dict(collections.Counter(rows_all.tolist())),
           "fa_kind_patterns": {str(k): v for k, v in kinds.most_common(10)},
           "fa_proto": dict(collections.Counter(int(CN[i, 0, 0]) for i in fa_idx))}
    (R.OUT / "results" / f"z1diag_{a.run}_s{a.seed}.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
