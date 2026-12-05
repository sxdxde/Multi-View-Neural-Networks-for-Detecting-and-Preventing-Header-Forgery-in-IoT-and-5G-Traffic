"""Score PREREG Z5 (nidd seeds 12-14) and Z6a/b/c (site_adapt variants, seeds 0-2) from result JSONs.

  python3 code/bi/z56_score.py [results_dir]   (default remote_mirror/results) -> <results_dir>/z56_score.json
"""
import json
import math
import sys
from pathlib import Path

import numpy as np

RD = Path(sys.argv[1] if len(sys.argv) > 1 else "remote_mirror/results")
RUNS = ["iot23", "mcfp", "mcfp_strict", "tii_ssrc23"]
EPS = 1.0  # percent


def load(p):
    return json.loads((RD / p).read_text())


def nanmean(v):
    v = [x for x in v if x is not None and not (isinstance(x, float) and math.isnan(x))]
    return float(np.mean(v)) if v else float("nan")


def z5():
    rows, cells_ok, th_exc, canon = [], True, 0, 0
    for s in (12, 13, 14):
        d = load(f"z5_nidd_s{s}.json")
        r = {"seed": s, "k": d["scan"]["k"], "flagged_benign_test_pct": d["scan"]["flagged_benign_test_pct"],
             "flagged_degenerate_malware_test_pct": d["scan"]["flagged_degenerate_malware_test_pct"]}
        for p in ("BAG", "FBN_D", "FBN_DS", "BAG+N_DS"):
            r[p + "_benign_recall"] = d[p]["benign_recall"]
            r[p + "_macro_f1"] = d[p]["macro_f1"]
        for a in ("packet_add2", "packet_split1"):
            x = d[a]
            for p in ("BAG", "FBN_D", "FBN_DS", "BAG+N_DS"):
                r[f"{a}_{p}"] = x.get(p)
            r[f"{a}_FBN_DS_bound"] = x.get("FBN_DS_bound")
            r[f"{a}_FBN_DS_exceeded"] = x.get("FBN_DS_exceeded")
            r[f"{a}_FBN_DS_probes"] = x.get("FBN_DS_probes")
            r[f"{a}_BAG_probes"] = x.get("BAG_probes")
            r[f"{a}_n_probes"] = x.get("n_probes")
            if x.get("FBN_DS", 100) > 2 or x.get("FBN_DS_exceeded"):
                cells_ok = False
        for h in ("header_a", "header_b", "header_m"):
            th_exc += sum(bool(v) for k, v in d[h].items() if k.endswith("_exceeded"))
            r[f"{h}_FBN_DS"] = d[h].get("FBN_DS")
        canon += sum(d["canon_input_changed"].values())
        rows.append(r)
    m = lambda k: nanmean([r[k] for r in rows])
    probes = m("packet_add2_FBN_DS_probes")
    crit = {"benign_recall": m("FBN_DS_benign_recall") >= m("BAG_benign_recall") - 0.5,
            "macro_f1": m("FBN_DS_macro_f1") >= m("BAG_macro_f1") - 1,
            "all_malware_TP_le2_no_exceed": cells_ok, "probes_add2_le2": probes <= 2,
            "TH_exceed_0": th_exc == 0, "canon_changes_0": canon == 0}
    return {"per_seed": rows, "means": {k: m(k) for k in rows[0] if k != "seed" and not k.endswith("exceeded")},
            "TH_exceedances": th_exc, "canon_changes": canon, "criteria": crit,
            "evasion_rate": f"a scanner probing < k distinct targets per 60 s per source (k = {[r['k'] for r in rows]}) is not flagged",
            "verdict": "PASS" if all(crit.values()) else "FAIL"}


def z6():
    out = {"Z6a": {}, "Z6b": {}, "Z6c": {"cells": []}}
    for run in RUNS:
        base = {s: load(f"site_{run}_s{s}.json") for s in (0, 1, 2)}
        b0 = nanmean([base[s]["BAG"]["benign_recall"] for s in base])
        z4 = nanmean([base[s]["Z4_budget"]["benign_recall"] for s in base])
        row = {"BAG": b0, "Z4_budget_f20": z4}
        for suf in ("f05", "f10"):
            ds = [load(f"site_{run}_s{s}_{suf}.json") for s in (0, 1, 2)]
            row[f"Z4_budget_{suf}"] = nanmean([d["Z4_budget"]["benign_recall"] for d in ds])
            row[f"BAG_{suf}"] = nanmean([d["BAG"]["benign_recall"] for d in ds])
            row[f"blind_miss_{suf}"] = max(d["Z4_budget"]["blind_miss"] for d in ds)
            row[f"exceed_{suf}"] = sum(bool(v) for d in ds for k, v in d["Z4_budget"].items() if k.endswith("exceeded"))
        out["Z6a"][run] = row
        ds = [load(f"site_{run}_s{s}_adabn.json") for s in (0, 1, 2)]
        ad = nanmean([d["Z4_budget"]["benign_recall"] for d in ds])
        bg = nanmean([d["BAG"]["benign_recall"] for d in ds])
        out["Z6b"][run] = {"BAG": bg, "adabn_Z4_budget": ad, "gain": ad - bg,
                           "blind_miss_max": max(d["Z4_budget"]["blind_miss"] for d in ds)}
        for p in ("p05", "p20"):
            for s in (0, 1, 2):
                d = load(f"site_{run}_s{s}_{p}.json")
                g = d["Z4_guard"]
                exc = sum(bool(v) for k, v in g.items() if k.endswith("exceeded"))
                out["Z6c"]["cells"].append({
                    "run": run, "seed": s, "poison": p, "class": d["poison"]["class"], "n_poison": d["poison"]["n"],
                    "n_capture": d["poison"]["n_s_cal"], "guard_accepted": d["guard_accepted"],
                    "cert_upper": d["Z4_cert_upper"], "guard_blind_miss": g["blind_miss"], "guard_exceed": exc,
                    "unguarded_blind_miss": d["Z4_budget"]["blind_miss"],
                    "unguarded_poison_blind_miss": d["Z4_budget"].get("poison_class_blind_miss"),
                    "unguarded_poison_cleared": d["Z4_budget"].get("poison_class_cleared"),
                    "guard_poison_cleared": g.get("poison_class_cleared"),
                    "BAG_poison_cleared": d["BAG"].get("poison_class_cleared"),
                    "BAG_benign": d["BAG"]["benign_recall"], "guard_benign": g["benign_recall"],
                    "unguarded_benign": d["Z4_budget"]["benign_recall"]})
    b = out["Z6b"]
    out["Z6b"]["prediction_lt10_on_ge3"] = sum(v["gain"] < 10 for k, v in b.items() if isinstance(v, dict)) >= 3
    c = out["Z6c"]["cells"]
    ok = sum(x["guard_blind_miss"] <= EPS for x in c)
    exc = sum(x["guard_exceed"] for x in c)
    out["Z6c"].update({"n_cells": len(c), "cells_blind_le1": ok, "header_exceed": exc,
                       "guard_rejects": sum(not x["guard_accepted"] for x in c),
                       "verdict": "PASS" if ok >= 0.95 * len(c) and exc == 0 else "FAIL"})
    return out


if __name__ == "__main__":
    res = {"Z5": z5(), "Z6": z6()}
    (RD / "z56_score.json").write_text(json.dumps(res, indent=1))
    z = res["Z5"]
    print("Z5", z["verdict"], z["criteria"], "TH", z["TH_exceedances"], "canon", z["canon_changes"])
    for r in z["per_seed"]:
        print(" s%d k=%d flagB=%.2f%% BAG %.2f FBN_D %.2f FBN_DS %.2f BAG+N_DS %.2f | F1 BAG %.2f DS %.2f | add2 all BAG %.2f DS %.2f (bnd %.2f) "
              "probes BAG %.1f DS %.2f | split1 DS %.2f" % (
                  r["seed"], r["k"], r["flagged_benign_test_pct"], r["BAG_benign_recall"], r["FBN_D_benign_recall"],
                  r["FBN_DS_benign_recall"], r["BAG+N_DS_benign_recall"], r["BAG_macro_f1"], r["FBN_DS_macro_f1"],
                  r["packet_add2_BAG"], r["packet_add2_FBN_DS"], r["packet_add2_FBN_DS_bound"],
                  r["packet_add2_BAG_probes"], r["packet_add2_FBN_DS_probes"], r["packet_split1_FBN_DS"]))
    w = res["Z6"]
    print("Z6a")
    for k, v in w["Z6a"].items():
        print(" ", k, {kk: round(vv, 2) for kk, vv in v.items()})
    print("Z6b prediction holds:", w["Z6b"]["prediction_lt10_on_ge3"])
    for k, v in w["Z6b"].items():
        if isinstance(v, dict):
            print(" ", k, {kk: round(vv, 2) for kk, vv in v.items()})
    print("Z6c", w["Z6c"]["verdict"], "cells", w["Z6c"]["n_cells"], "ok", w["Z6c"]["cells_blind_le1"],
          "exc", w["Z6c"]["header_exceed"], "rejects", w["Z6c"]["guard_rejects"])
    for x in w["Z6c"]["cells"]:
        print("  %-11s s%d %s %-14s n=%3d/%4d acc=%d ub=%.2f | guard miss %.2f poisC %.1f benign %.1f | unguarded miss %.2f poisMiss %s poisC %s benign %.1f | BAG benign %.1f poisC %s" % (
            x["run"], x["seed"], x["poison"], x["class"][:14], x["n_poison"], x["n_capture"], x["guard_accepted"],
            x["cert_upper"], x["guard_blind_miss"], x["guard_poison_cleared"] or 0, x["guard_benign"],
            x["unguarded_blind_miss"], x["unguarded_poison_blind_miss"], x["unguarded_poison_cleared"],
            x["unguarded_benign"], x["BAG_benign"], x["BAG_poison_cleared"]))
