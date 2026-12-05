"""Phase R0: reproduce the earlier MCFP random-split numbers (paper Table g_n2, 3-seed means) from the saved weights.

Targets (CNS-29 tables/g_n2.tex, MCFP row): clean macro-F1 F 80.4, B 76.4, F+B 90.2, F+B+C 89.1 (C = C_A);
header attack uncond. % (worst of a, b, m): B 1.05, F+B 0.74, F+B+C 0.21; benign recall F 97.8, F+B 96.4.
Pass: every clean macro-F1 3-seed mean within 0.1 point.
  python code/r0_reproduce.py [run]
"""
import json, os, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent / "prev" / "sprint"))
import numpy as np
import common as C
import e0_baselines as E0
import c1_length_view as C1

RUN = sys.argv[1] if len(sys.argv) > 1 else "mcfp"
TARGET = {"F": 80.4, "B": 76.4, "gate": 90.2, "gate+C_A": 89.1}
rows = []
for seed in (0, 1, 2):
    t = time.time()
    s = C.suite(RUN, "random", seed)
    print(f"seed {seed}: suite {time.time()-t:.0f}s", flush=True)
    F, B = E0.members(RUN, "random", seed, s)
    V = C.logits(s, f"{RUN}_random_{seed}_C_A", C1.length_fn(s, RUN, "random", seed, "A"), blind=True)
    for name, mem, blind in (("F", [F], ()), ("B", [B], (B,)), ("gate", [F, B], (B,)), ("gate+C_A", [F, B, V], (B, V))):
        r = {"run": RUN, "seed": seed, **C.score(s, mem, blind, name=name)}
        r["header_uncond_worst_ab"] = max(r["uncond_a"], r["uncond_b"])
        rows.append(r)
        print(seed, name, {k: r[k] for k in ("clean_f1", "benign_recall", "uncond_a", "uncond_b", "evaded_a", "evaded_b")}, flush=True)
out = {"rows": rows, "summary": {}}
ok = True
for name, tgt in TARGET.items():
    v = [r["clean_f1"] for r in rows if r["method"] == name]
    m = float(np.mean(v)); d = m - tgt; ok &= abs(d) <= 0.1 + 1e-9
    out["summary"][name] = {"seeds": v, "mean": round(m, 2), "target": tgt, "delta": round(d, 2), "pass": abs(d) <= 0.1 + 1e-9}
    print(f"{name}: per-seed {v} mean {m:.2f} target {tgt} delta {d:+.2f}", flush=True)
for name in ("F", "gate"):
    br = [r["benign_recall"] for r in rows if r["method"] == name]
    out["summary"][name]["benign_recall_mean"] = round(float(np.mean(br)), 2)
out["pass"] = bool(ok)
print("R0 PASS" if ok else "R0 FAIL", flush=True)
Path("results").mkdir(exist_ok=True)
Path(f"results/{os.environ.get('JOB_NAME', 'r0')}.json").write_text(json.dumps(out, indent=1, default=float))
