"""Canonical view of member N for the earlier 5gad2022 run (PREREG Extension Z1).

Each 5gad2022 flow is matched to the raw captures as in validate_converter.py (same capture, 5-tuple, first timestamp
within 1 ms, byte-identical 5x320 image). Matched flows get the canonical view (canon.py) and its record-level attacks;
unmatched flows get avail = False (no N; excluded from Z1 numbers on 5gad2022, coverage reported).

  python build_5gad_canon.py <5gad raw dir> <dir with 5gad2022.npy/.csv> <out npz>
"""
import collections
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import canon as K  # noqa: E402
import convert as C  # noqa: E402


def main(raw, old_dir, out, mode=""):
    old = pd.read_csv(Path(old_dir) / "5gad2022.csv", keep_default_na=False)
    OX = np.load(Path(old_dir) / "5gad2022.npy").reshape(-1, 5, 320)
    recs = [([], None)] * len(old)
    total = np.zeros(len(old), int)
    protos = old["proto"].astype(int).tolist()
    avail = np.zeros(len(old), bool)
    stats = collections.Counter()
    for cap in sorted(old.capture.unique()):
        kind, name = cap.split("__", 1)
        if kind == "Attacks":
            cands = sorted(Path(raw).glob(f"Attacks/{name}/allcap_{name}*.pcapng")) or sorted(Path(raw).glob(f"Attacks/{name}/locap_{name}*.pcapng"))
        else:
            cands = list(Path(raw).glob(f"{kind}/{name}.pcapng"))
        rows = np.flatnonzero((old.capture == cap).to_numpy())
        if not cands:
            stats["no_raw"] += len(rows)
            continue
        flows = C.assemble([str(cands[0])], "outer", keep_records=True)
        idx = collections.defaultdict(list)
        for f in flows:
            idx[(f["proto"], f["src"], f["sport"], f["dst"], f["dport"])].append(f)
        for i in rows:
            r = old.iloc[i]
            key = (int(r.proto), str(r.src), int(r.sport or 0), str(r.dst), int(r.dport or 0))
            m = [f for f in idx.get(key, []) if abs(f["ts_first"] - float(r.ts_first)) < 1e-3]
            if not m:
                stats["unmatched"] += 1
                continue
            f = m[0]
            new = np.zeros((5, 320), np.uint8)
            for j, row in enumerate(f["rows"]):
                new[j] = row
            if not (new == OX[i]).all():
                stats["not_identical"] += 1
                continue
            recs[i] = (f.get("recs", []), f.get("icmp"))
            total[i] = f["n"]
            avail[i] = True
            stats["matched"] += 1
        print(cap, dict(stats), flush=True)
    clean, att, viol = K.check_invariance(recs, protos, seed=0)
    for k in att:
        att[k][1][:] &= avail
    np.savez_compressed(out, clean=clean, avail=avail, **{k: v[0] for k, v in att.items()},
                        **{f"{k}_applied": v[1] for k, v in att.items()})
    if mode == "latency":  # W16
        fa = np.array([K.final_at(r, p, ic) if a else (0, 0) for (r, ic), p, a in zip(recs, protos, avail)])
        np.savez_compressed(str(out).replace(".npz", "_latency.npz"), n_final=fa[:, 0], rows=fa[:, 1], avail=avail,
                            n_records=np.array([len(r) for r, _ in recs]), total_packets=total)
    by_class = old.assign(avail=avail).groupby("class")["avail"].agg(["sum", "count"]).to_dict("index")
    print("TOTAL", dict(stats), "invariance violations", viol, "by class", by_class, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:5])
