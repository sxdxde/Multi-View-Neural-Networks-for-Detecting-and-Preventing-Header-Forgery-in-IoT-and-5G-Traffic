"""PREREG E3 / P3: rule-selected loss vs ERM (ce) on host splits.

Benign recall (argmax) of rule loss minus ce, per run, 3-seed mean; paired bootstrap (2,000 resamples of benign test
flows within each seed, same flows for both losses), one-sided p for difference > 0, Holm over the 4 collapsed runs.
Random-split macro-F1 drop of the rule loss vs ce (from results JSON). -> results/e3_p3.json

  python code/bi/e3_stats.py
"""
import json
from pathlib import Path

import numpy as np

import run as R

RULE = {"5gad2022": "gdro", "ciciot2022": "gdro", "iot23": "hbdann", "mcfp": "hbdann", "mcfp_strict": "hbdann",
        "tii_ssrc23": "hbdann", "pfcp5gc": "hbdann", "nidd": "gdro", "sage5g_pfcp": "gdro"}
COLLAPSED = ["iot23", "mcfp_strict", "tii_ssrc23", "mcfp"]
NB = 2000


def recall_parts(run, split, loss, seed):
    z = np.load(R.OUT / "logits" / f"{run}_{split}_mobilenetv2_{loss}_s{seed}.npz")
    meta, _ = R.load(run)
    classes = sorted(meta["class"].unique())
    bc = np.isin(classes, list(R.BENIGN))
    y, logit = z["y"], z["clean"]
    ben = bc[y]
    return bc[logit.argmax(1)][ben], z["test_index"][ben]


def main():
    rng = np.random.default_rng(0)
    out = {}
    for run, rule in RULE.items():
        diffs, boots, ok = [], np.zeros(NB), True
        per_seed = []
        for s in (0, 1, 2):
            try:
                a, ia = recall_parts(run, "host", rule, s)
                b, ib = recall_parts(run, "host", "ce", s)
            except FileNotFoundError as e:
                ok = False
                print("missing", e)
                break
            assert (ia == ib).all(), "test flows differ between losses"
            d = 100 * (a.mean() - b.mean())
            diffs.append(d)
            per_seed.append({"seed": s, "rule": 100 * a.mean(), "ce": 100 * b.mean(), "n_benign": int(len(a))})
            idx = rng.integers(0, len(a), (NB, len(a)))
            boots += 100 * (a[idx].mean(1) - b[idx].mean(1)) / 3
        if not ok:
            continue
        rf = {}
        for loss in ("ce", rule):
            v = []
            for s in (0, 1, 2):
                f = R.OUT / "results" / f"{run}_random_mobilenetv2_{loss}_s{s}.json"
                if f.exists():
                    v.append(json.loads(f.read_text())["clean"]["macro_f1"])
            rf[loss] = float(np.mean(v)) if len(v) == 3 else None
        out[run] = {"rule": rule, "benign_recall_diff": float(np.mean(diffs)), "per_seed": per_seed,
                    "ci95": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
                    "p_one_sided_gt0": float((boots <= 0).mean()), "p_one_sided_gt10": float((boots <= 10).mean()),
                    "random_macro_f1": rf,
                    "random_f1_drop": (rf["ce"] - rf[rule]) if rf["ce"] is not None and rf[rule] is not None else None}
    # Holm over the 4 collapsed runs (difference > 0)
    ps = sorted((out[r]["p_one_sided_gt0"], r) for r in COLLAPSED if r in out)
    m = len(ps)
    prev = 0.0
    for i, (p, r) in enumerate(ps):
        adj = min(1.0, max(prev, (m - i) * p))
        out[r]["holm_p_gt0"] = adj
        prev = adj
    passes = [r for r in COLLAPSED if r in out and out[r]["benign_recall_diff"] >= 10
              and out[r]["random_f1_drop"] is not None and out[r]["random_f1_drop"] <= 2]
    out["P3"] = {"collapsed_runs_passing": passes, "n_pass": len(passes), "verdict": "PASS" if len(passes) >= 3 else "FAIL"}
    (R.OUT / "results" / "e3_p3.json").write_text(json.dumps(out, indent=1))
    for r, v in out.items():
        if r != "P3":
            print(f"{r:12s} {v['rule']:7s} diff {v['benign_recall_diff']:+6.2f} CI {v['ci95'][0]:+.2f}..{v['ci95'][1]:+.2f} "
                  f"p>0 {v['p_one_sided_gt0']:.4f} holm {v.get('holm_p_gt0', float('nan')):.4f} F1drop {v['random_f1_drop']}")
    print(out["P3"])


if __name__ == "__main__":
    main()
