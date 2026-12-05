"""Converter check (Phase D): re-convert 5GAD-2022 raw captures with convert.py (layout outer) and compare, flow by flow,
with the earlier project's 5gad2022 images (litcvit-flows). Flows are matched on (proto, src, sport, dst, dport) and
first-packet timestamp (|dt| < 1 ms). Reports byte-identical share, and for mismatches which region differs
(header bytes 0-79 / payload 80-319 / packet count). Also dumps 100 decoded packets per protocol for hand checking.

  python validate_converter.py <5gad raw dir> <earlier flows dir> <out json>
"""
import collections
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import convert as C  # noqa: E402


def main(raw, old_dir, out):
    old = pd.read_csv(Path(old_dir) / "5gad2022.csv", keep_default_na=False)
    OX = np.load(Path(old_dir) / "5gad2022.npy").reshape(-1, 5, 320)
    res = collections.Counter()
    examples = collections.defaultdict(list)
    per_cap = {}
    for cap in sorted(old.capture.unique()):
        kind, name = cap.split("__", 1)
        if kind == "Attacks":
            cands = sorted(Path(raw).glob(f"Attacks/{name}/allcap_{name}*.pcapng")) or sorted(Path(raw).glob(f"Attacks/{name}/locap_{name}*.pcapng"))  # the earlier images include handshakes, so not the attack-only Attacks_*.pcapng
        else:
            cands = list(Path(raw).glob(f"{kind}/{name}.pcapng"))
        if not cands:
            res["captures_missing_raw"] += 1
            continue
        flows = C.assemble([str(cands[0])], "outer")
        idx = collections.defaultdict(list)
        for f in flows:
            idx[(f["proto"], f["src"], f["sport"], f["dst"], f["dport"])].append(f)
        o = old[old.capture == cap]
        c = collections.Counter()
        for i, r in o.iterrows():
            key = (int(r.proto), str(r.src), int(r.sport or 0), str(r.dst), int(r.dport or 0))
            m = [f for f in idx.get(key, []) if abs(f["ts_first"] - float(r.ts_first)) < 1e-3]
            if not m:
                c["unmatched"] += 1
                continue
            f = m[0]
            new = np.zeros((5, 320), np.uint8)
            for j, row in enumerate(f["rows"]):
                new[j] = row
            ref = OX[i]
            if (new == ref).all():
                c["identical"] += 1
            else:
                c["differ"] += 1
                if len(f["rows"]) != int(r.packets):
                    c["differ_packet_count"] += 1
                elif (new[:, :80] != ref[:, :80]).any():
                    c["differ_header"] += 1
                else:
                    c["differ_payload_only"] += 1
                if len(examples["mismatch"]) < 5:
                    j = int(np.flatnonzero((new != ref).any(1))[0])
                    pos = np.flatnonzero(new[j] != ref[j])[:10].tolist()
                    examples["mismatch"].append({"capture": cap, "row": int(i), "packet": j, "positions": pos,
                                                 "new": new[j, pos].tolist(), "old": ref[j, pos].tolist()})
        per_cap[cap] = dict(c)
        res.update(c)
        print(cap, dict(c), flush=True)
    # hand-check dump: 100 packets per protocol from the first attack capture, decoded fields
    dump = collections.defaultdict(list)
    first = sorted(Path(raw).glob("Attacks/*/allcap_*.pcapng"))[:3]
    for pc in first:
        for ts, ip in C.packets(str(pc)):
            p = C.parse_ip(ip)
            if p is None:
                continue
            pr = {6: "tcp", 17: "udp", 1: "icmp", 58: "icmpv6", 132: "sctp"}.get(p["proto"], "other")
            if C.gtpu_inner(ip, p) is not None:
                pr = "gtpu"
            if len(dump[pr]) >= 100:
                continue
            row = C.row_standard(ip, p)
            dump[pr].append({"ihl": p["ihl"], "l4h": p["l4h"], "total": p["total"], "header_hex": bytes(row[:p["pay"] if p["pay"] < 80 else 80]).hex(),
                             "payload_len_in_row": int((row[80:] != 0).sum())})
    Path(out).write_text(json.dumps({"total": dict(res), "per_capture": per_cap, "examples": examples,
                                     "hand_check_counts": {k: len(v) for k, v in dump.items()}}, indent=1))
    Path(out).with_suffix(".handcheck.json").write_text(json.dumps(dump, indent=0))
    print("TOTAL", dict(res))


if __name__ == "__main__":
    main(*sys.argv[1:4])
