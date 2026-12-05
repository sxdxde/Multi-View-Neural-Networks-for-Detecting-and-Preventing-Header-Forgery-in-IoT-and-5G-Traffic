"""Score PREREG Extension Q (Q1-Q8) from result JSONs. python3 code/bi/q_score.py [results_dir] -> <dir>/q_score.json"""
import glob, json, sys
from pathlib import Path
import numpy as np
RD = Path(sys.argv[1] if len(sys.argv) > 1 else "remote_mirror/results")
L = lambda f: json.loads((RD / f).read_text())
COL = "iot23 mcfp mcfp_strict tii_ssrc23".split()
OTH = "5gad2022 ciciot2022 nidd pfcp5gc sage5g_pfcp".split()
out = {}

# Q1
rows = {}
for r in "5gad2022 ciciot2022 iot23 mcfp mcfp_strict nidd pfcp5gc sage5g_pfcp tii_ssrc23".split():
    d = [L(f"e5_{r}_host_s{s}.json") for s in (0, 1, 2)]
    bag = np.mean([x["BAG"]["macro_f1"] for x in d]); fl = np.mean([x["tiered_Flabel_exploratory"]["macro_f1"] for x in d])
    rows[r] = {"BAG": bag, "tiered": np.mean([x["tiered"]["macro_f1"] for x in d]), "tiered_FL": fl, "delta": fl - bag,
               "mac_reduction": np.mean([x["cost"]["mac_reduction_pct"] for x in d]),
               "exceed": sum(bool(x[k]["bound_exceeded"]) for x in d for k in x if k.startswith("attack_")),
               "violations": sum(x["bound_input_violations"] for x in d)}
out["Q1"] = {"runs": rows, "within1": sum(abs(v["delta"]) <= 1 or v["delta"] > -1 for v in rows.values()),
             "exceed": sum(v["exceed"] for v in rows.values()), "violations": sum(v["violations"] for v in rows.values())}
out["Q1"]["verdict"] = "PASS" if out["Q1"]["exceed"] == 0 and out["Q1"]["violations"] == 0 and out["Q1"]["within1"] >= 6 else "FAIL"

# Q2
cells = []
for r in COL + OTH:
    for sfx in (["", "_p20", "_p300"] if r in COL else [""]):
        for s in (0, 1, 2):
            d = L(f"site_{r}_s{s}_fst{sfx}.json")
            for e in ("e1", "e2"):
                q = d[f"Q2_fst_{e}"]
                cells.append({"run": r, "poison": sfx, "seed": s, "eps": e, "status": q["status"], "miss": q["blind_miss"],
                              "exceed": sum(bool(v) for k, v in q.items() if k.endswith("exceeded")),
                              "gain": q["benign_recall"] - d["BAG"]["benign_recall"], "old_guard": bool(d["guard_accepted"])})
e1 = [c for c in cells if c["eps"] == "e1"]
unp = [c for c in e1 if c["run"] in COL and c["poison"] == ""]
out["Q2"] = {"n_cells": len(e1), "miss_le1": sum(c["miss"] <= 1 for c in e1), "exceed": sum(c["exceed"] for c in e1),
             "accepted_FST": sum(c["status"] == "adapted" for c in unp), "accepted_old_guard": sum(c["old_guard"] for c in unp),
             "n_unpoisoned_collapsed": len(unp),
             "eps2_accepted": sum(c["status"] == "adapted" for c in cells if c["eps"] == "e2" and c["run"] in COL and c["poison"] == ""),
             "eps2_max_miss": max(c["miss"] for c in cells if c["eps"] == "e2"),
             "uncertified_cells": [(c["run"], c["seed"]) for c in e1 if c["status"] == "uncertified_BAG"],
             "gain_by_run": {r: float(np.mean([c["gain"] for c in e1 if c["run"] == r and c["poison"] == ""])) for r in COL + OTH}}
out["Q2"]["verdict"] = "PASS" if out["Q2"]["miss_le1"] >= 0.95 * len(e1) and out["Q2"]["exceed"] == 0 and \
    out["Q2"]["accepted_FST"] > out["Q2"]["accepted_old_guard"] else "FAIL"

# Q3-Q5
for r in ("nidd", "5gad2022"):
    A = json.loads((RD / f"q_ablate_{r}.json").read_text())
    out[f"Q3_{r}"] = {p: {k: float(np.nanmean([x["ablation"][p].get(k, np.nan) for x in A]))
                          for k in ("benign_recall", "attack_recall", "add2", "add2_probes", "split1", "header_a", "header_b", "header_m")}
                      for p in A[0]["ablation"]}
    out[f"Q5_{r}"] = A[0].get("latency")
    if r == "nidd":
        out["Q4_window"] = {k: {kk: float(np.mean([x["window_grid"][k][kk] for x in A])) for kk in
                                ("k", "evade_below_targets_per_min", "flagged_benign_test_pct", "FBN_DS_benign_recall", "add2_all", "add2_probes")}
                            for k in A[0]["window_grid"]}
        out["Q4_slow"] = {s: {nm: {kk: float(np.mean([x["slow_scan"][s][nm][kk] for x in A])) for kk in
                                   ("probes_flagged_pct", "add2_probes_acquitted", "benign_flagged_pct")}
                              for nm in ("window60", "trw", "either")} for s in A[0]["slow_scan"]}
        out["Q4_trw"] = [x["trw"] for x in A]
# Q6
out["Q6"] = json.loads((RD / "q_bayes.json").read_text())
# Q7
q7 = {}
for split, seeds in (("random", (6, 7, 8)), ("host", (0, 1, 2))):
    for r in "5gad2022 ciciot2022 iot23 mcfp mcfp_strict nidd pfcp5gc sage5g_pfcp tii_ssrc23 ustc".split():
        try:
            d = [L(f"q_ctx_{r}_{split}_s{s}.json") for s in seeds]
        except FileNotFoundError:
            continue
        q7[f"{r}_{split}"] = {"gain": float(np.mean([x["ctx"]["benign_recall"] - x["BAG"]["benign_recall"] for x in d])),
                              "ctx_only_bal_acc": float(np.mean([x["bal_acc_ctx_only"] for x in d])),
                              "exceed": sum(bool(x[f"header_{a}"][m + "_exceeded"]) for x in d for a in "abm" if f"header_{a}" in x for m in ("BAG", "ctx")),
                              "att_drop": float(np.mean([x["BAG"]["attack_recall"] - x["ctx"]["attack_recall"] for x in d]))}
out["Q7"] = {"cells": q7}
both = lambda r: q7.get(f"{r}_random", {}).get("gain", 0) >= 5 and q7.get(f"{r}_host", {}).get("gain", 0) >= 5
out["Q7"]["verdict"] = "PASS" if (both("iot23") or both("tii_ssrc23")) else "FAIL"
# Q8
q8 = {}
for r in "5gad2022 ciciot2022 iot23 mcfp mcfp_strict nidd tii_ssrc23 ustc".split():
    try:
        d = [L(f"e5_{r}_random_s{s}_sgr.json") for s in (0, 1, 2)]
    except FileNotFoundError:
        continue
    b = [L(f"e5_{r}_random_s{s}.json") for s in (0, 1, 2)]
    q8[r] = {"certified": [x["sgr"]["certified"] for x in d], "shift": [x["sgr"].get("shift") for x in d],
             "test_err_pct": [100 * x["tier0_vs_B_on_resolved"]["tier0_errors"] / max(x["tier0_vs_B_on_resolved"]["n_resolved"], 1) for x in d],
             "tier0_acc": float(np.mean([x["tier0_vs_B_on_resolved"]["tier0_acc"] for x in d])),
             "B_acc": float(np.mean([x["tier0_vs_B_on_resolved"]["B_acc"] for x in d])),
             "tiered_FL_delta": float(np.mean([x["tiered_Flabel_exploratory"]["macro_f1"] - x["BAG"]["macro_f1"] for x in d])),
             "old_tiered_FL_delta": float(np.mean([x["tiered_Flabel_exploratory"]["macro_f1"] - x["BAG"]["macro_f1"] for x in b])),
             "mac_red": float(np.mean([x["cost"]["mac_reduction_pct"] for x in d])),
             "old_mac_red": float(np.mean([x["cost"]["mac_reduction_pct"] for x in b])),
             "exceed": sum(bool(x[k]["bound_exceeded"]) for x in d for k in x if k.startswith("attack_"))}
if q8:
    cert = [(e, c) for v in q8.values() for e, c in zip(v["test_err_pct"], v["certified"]) if c]
    out["Q8"] = {"runs": q8, "valid_cells": f"{sum(e <= 0.5 for e, _ in cert)}/{len(cert)}",
                 "acc_ge_B_runs": sum(v["tier0_acc"] >= v["B_acc"] for v in q8.values()),
                 "F1_within1_runs": sum(v["tiered_FL_delta"] > -1 for v in q8.values()),
                 "mac30_runs": sum(v["mac_red"] >= 30 for v in q8.values()), "n_runs": len(q8)}
    out["Q8"]["verdict"] = "PASS" if (len(cert) and sum(e <= 0.5 for e, _ in cert) >= 0.95 * len(cert) and out["Q8"]["acc_ge_B_runs"] >= 5
                                      and out["Q8"]["F1_within1_runs"] >= 6 and out["Q8"]["mac30_runs"] >= 6) else "FAIL"
(RD / "q_score.json").write_text(json.dumps(out, indent=1, default=float))
for k in ("Q1", "Q2", "Q7", "Q8"):
    if k in out:
        print(k, out[k]["verdict"], {kk: vv for kk, vv in out[k].items() if kk not in ("runs", "cells", "gain_by_run", "uncertified_cells")})
