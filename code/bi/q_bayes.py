"""Amendment Q6 (W9): how many of BAG's false alarms are forced by the blind view itself.

Any blind pipeline is a function of the blind input v (B's header-masked image, and C's length features). Group test
flows by exact v; view v holds b_v benign and m_v malware flows. A rule that clears a set S of views has benign recall
sum_{v in S} b_v / B and blind miss sum_{v in S} m_v / M. The best achievable benign recall at blind miss <= eps is a
fractional knapsack: clear views in increasing m_v / b_v until the malware budget eps*M is spent (the last view
fractionally). This oracle sees the test labels, so the result is an UPPER bound on any blind rule's benign recall on
these flows (exact-duplicate views only; near-duplicates make the true limit lower still).

  python code/bi/q_bayes.py --runs iot23 tii_ssrc23 ... --seeds 6 7 8   -> results/q_bayes.json
"""
import argparse
import hashlib
import json

import numpy as np

import x_ext as X
from x_ext import E5, R

EPS = [0.0, 0.005, 0.01, 0.02]


def keys(A):
    A = np.ascontiguousarray(A.reshape(len(A), -1))
    return np.array([hashlib.blake2b(r.tobytes(), digest_size=12).hexdigest() for r in A])


def frontier(key, yb, eps):
    u, inv = np.unique(key, return_inverse=True)
    b = np.bincount(inv, weights=yb.astype(float), minlength=len(u))
    m = np.bincount(inv, weights=(~yb).astype(float), minlength=len(u))
    B, M = b.sum(), m.sum()
    order = np.lexsort((-b, m / np.maximum(b, 1e-12)))  # increasing m/b, ties: larger b first
    order = order[b[order] > 0]
    budget, got = eps * M, 0.0
    for v in order:
        if m[v] <= budget + 1e-12:
            budget -= m[v]
            got += b[v]
        else:
            got += b[v] * budget / m[v]
            break
    collide = np.isin(inv, np.flatnonzero((b > 0) & (m > 0)))
    return 100 * got / B, 100 * float(collide[yb].mean()), 100 * float(collide[~yb].mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[6, 7, 8])
    a = ap.parse_args()
    out = {}
    for run in a.runs:
        layout = R.LAYOUT.get(run, "ip")
        meta, Xall = R.load(run)
        classes = sorted(meta["class"].unique())
        bc = np.isin(classes, list(R.BENIGN))
        y = meta["class"].map({c: i for i, c in enumerate(classes)}).to_numpy()
        X3 = np.asarray(Xall).reshape(len(Xall), 5, 320)
        vb = keys(R.zero_m_np(X3, layout))
        cf = np.asarray(E5.c_features(X3, layout), dtype=np.float64)
        vbc = np.array([h + hashlib.blake2b(np.ascontiguousarray(c).tobytes(), digest_size=8).hexdigest()
                        for h, c in zip(vb, cf)])
        rows = []
        for s in a.seeds:
            _, te = R.split(meta, "random", s)
            yb = bc[y[te]]
            r = {"seed": s, "n_benign": int(yb.sum()), "n_malware": int((~yb).sum())}
            for nm, key in (("B_view", vb[te]), ("BC_view", vbc[te])):
                for e in EPS:
                    br, cb, cm = frontier(key, yb, e)
                    r[f"{nm}_max_benign_recall_eps{e}"] = br
                r[f"{nm}_benign_colliding_pct"] = cb
                r[f"{nm}_malware_colliding_pct"] = cm
            f = R.OUT / "results" / f"y_{run}_s{s}_base.json"
            if f.exists():
                y_ = json.loads(f.read_text())
                for m in ("BAG", "budget", "B"):
                    r[f"actual_{m}_benign_recall"] = y_[m]["benign_recall"]
                r["actual_budget_blind_miss"] = y_["budget"]["blind_miss"]
                br, _, _ = frontier(vbc[te], yb, y_["budget"]["blind_miss"] / 100)
                r["BC_view_max_benign_recall_at_budget_miss"] = br
            rows.append(r)
            print(run, r, flush=True)
        out[run] = rows
    (R.OUT / "results" / "q_bayes.json").write_text(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()
