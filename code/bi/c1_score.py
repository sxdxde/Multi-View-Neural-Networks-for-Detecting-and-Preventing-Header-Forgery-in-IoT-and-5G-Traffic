"""Score Amendment C1 (YaTC comparator) vs MobileNetV2 from run.py result JSONs. -> results/c1_score.json"""
import json, sys
from pathlib import Path
import numpy as np
RD = Path(sys.argv[1] if len(sys.argv) > 1 else "remote_mirror/results")
RUNS = "5gad2022 ciciot2022 iot23 mcfp mcfp_strict nidd tii_ssrc23 pfcp5gc sage5g_pfcp ustc".split()
ORIG7 = "5gad2022 ciciot2022 iot23 mcfp mcfp_strict tii_ssrc23 ustc".split()
def ld(n):
    p = RD / n
    return json.loads(p.read_text()) if p.exists() else None
def fm(L, a):
    v = [x[f'attack_{a}']['cond'] for x in L if f'attack_{a}' in x and x[f'attack_{a}'].get('cond') is not None]
    return float(np.mean(v)) if v else float('nan')
out = {}
for r in RUNS:
    row = {}
    for m in ("yatc", "mobilenetv2"):
        F = [ld(f"{r}_random_{m}_ce_s{s}.json") for s in (0, 1, 2)]
        B = [ld(f"{r}_random_{m}_mask_s{s}.json") for s in (0, 1, 2)]
        F = [x for x in F if x]; B = [x for x in B if x]
        if not F: continue
        row[m] = {"F_macro_f1": float(np.mean([x["clean"]["macro_f1"] for x in F])),
                  "B_macro_f1": float(np.mean([x["clean"]["macro_f1"] for x in B])) if B else None,
                  "F_forge_cond": {a: fm(F, a) for a in "abm" if any(f"attack_{a}" in x for x in F)},
                  "B_forge_cond": {a: fm(B, a) for a in "abm" if any(f"attack_{a}" in x for x in B)} if B else None,
                  "params": F[0]["params"], "n_seeds": len(F)}
    out[r] = row
y = lambda r: out[r].get("yatc"); mo = lambda r: out[r].get("mobilenetv2")
c1 = sum(max(y(r)["F_forge_cond"].values()) >= 50 for r in ORIG7 if y(r))
c2 = all(max(y(r)["B_forge_cond"].values()) < 1e-6 for r in RUNS if y(r) and y(r)["B_forge_cond"])
c3 = sum(abs(y(r)["F_macro_f1"] - mo(r)["F_macro_f1"]) <= 2 for r in RUNS if y(r) and mo(r))
res = {"per_run": out, "forged_ge50_on_orig7": c1, "blind_clears_0_everywhere": c2, "within2_of_mobilenet": c3,
       "verdict": "PASS" if c1 >= 5 and c2 and c3 >= 7 else "FAIL"}
(RD / "c1_score.json").write_text(json.dumps(res, indent=1))
print(res["verdict"], "forge>=50 on", c1, "/7 | blind 0%:", c2, "| within2:", c3, "/10")
for r in RUNS:
    if y(r): print("%-12s YaTC F1 %.1f (B %.1f) forge a/b/m %s | MBv2 F1 %.1f" % (r, y(r)["F_macro_f1"], y(r)["B_macro_f1"] or -1,
          {k: round(v) for k, v in y(r)["F_forge_cond"].items()}, mo(r)["F_macro_f1"] if mo(r) else -1))
