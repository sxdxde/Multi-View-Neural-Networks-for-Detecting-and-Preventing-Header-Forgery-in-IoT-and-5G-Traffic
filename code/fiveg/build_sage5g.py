"""Build the `sage5g_pfcp` run (5G-Attacks, github clem272001/5G-Attacks @9d0dac9, Apache-2.0; used by SAGE-5GC) in the
`pfcp` layout.

Ground truth follows the dataset's own Label.py rule for PFCP attacks: in an attack scenario's capture, a PFCP request
whose IPv4 header carries options (IHL > 5 words, `ip.hdr_len > 20`) is the attack (the attack tool adds IP options);
we add that a UPF response takes the label of the most recent earlier request from that peer with the sequence number
it echoes (TS 29.244 6.4). All other PFCP messages are Benign. The pfcp layout strips the IP header, so the label
artefact (IP options / header length) is NOT visible to any model. Scenarios: Dataset_2 and Dataset_3 pcaps
(two capture sessions); nmap / reverse-shell / CVE captures contain no labelled PFCP attack and give Benign PFCP only.

  python build_sage5g.py <repo_dir> <out_dir>
"""
import collections
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import convert as C  # noqa: E402
from build_pfcp5gc import REQUEST_TYPES, seq_of  # noqa: E402

SCEN = [("pfcp-DoS", "Flood"), ("flood_attack", "Flood"), ("Deletion", "Deletion"), ("deletion_attack", "Deletion"),
        ("Modification", "Modification"), ("modification_attack", "Modification"), ("pdn", "PDN0")]
CAP = 10000


def scenario(name):
    return next((c for k, c in SCEN if k in name), None)


def build_file(path, cls):
    msgs = []
    for ts, ip in C.packets(path):
        p = C.parse_ip(ip)
        if p is None or p["version"] != 4 or p["proto"] != 17 or C.PFCP_PORT not in (p["sport"], p["dport"]):
            continue
        msg = bytes(ip[p["pay"]:p["total"]])
        if len(msg) >= 8:
            msgs.append((ts, p, msg))
    labels, last = [], {}
    for ts, p, msg in msgs:
        if msg[1] in REQUEST_TYPES:
            lab = cls if (cls and p["ihl"] > 20) else "Benign"
            last[(p["src"], seq_of(msg))] = lab
        else:
            lab = last.get((p["dst"], seq_of(msg)), "Benign")
        labels.append(lab)
    flows, open_ = [], {}
    for (ts, p, msg), lab in zip(msgs, labels):
        key = (*sorted([(p["src"], p["sport"]), (p["dst"], p["dport"])]), lab)
        f = open_.get(key)
        if f is None or f["n"] >= C.PACKETS or ts - f["ts_last"] > C.PFCP_GAP:
            f = {"class": lab, "ts_first": ts, "ts_last": ts, "src": p["src"], "sport": p["sport"], "dst": p["dst"],
                 "dport": p["dport"], "rows": [], "types": [], "dirs": [], "n": 0}
            flows.append(f)
            open_[key] = f
        f["ts_last"], f["n"] = ts, f["n"] + 1
        row = np.zeros(C.ROW, np.uint8)
        row[:min(len(msg), C.ROW)] = np.frombuffer(msg[:C.ROW], np.uint8)
        f["rows"].append(row)
        f["types"].append(msg[1])
        f["dirs"].append(0 if p["src"] == f["src"] else 1)
    return flows, collections.Counter(labels)


def main(repo, out):
    out = Path(out)
    flows, report = [], []
    for ds in ("Dataset_2", "Dataset_3"):
        for f in sorted((Path(repo) / "Datasets" / ds).glob("pcap_files_*/*.pcap")):
            cls = scenario(f.name)
            fl, cnt = build_file(f, cls)
            for x in fl:
                x["capture"] = f"{ds}__{f.stem}"
            flows += fl
            report.append({"capture": f"{ds}__{f.stem}", "scenario": cls, "messages": dict(cnt),
                           "windows": dict(collections.Counter(x["class"] for x in fl))})
            print(report[-1], flush=True)
    rng = np.random.default_rng(0)
    by = collections.defaultdict(list)
    for i, f in enumerate(flows):
        by[f["class"]].append(i)
    keep = sorted(j for idx in by.values() for j in (rng.choice(idx, CAP, replace=False) if len(idx) > CAP else idx))
    X = np.zeros((len(keep), C.PACKETS, C.ROW), np.uint8)
    recs = []
    for n, i in enumerate(keep):
        f = flows[i]
        X[n, :len(f["rows"])] = np.stack(f["rows"])
        recs.append({"class": f["class"], "capture": f["capture"], "flow_id": i, "ts_first": f["ts_first"], "proto": 17,
                     "src": f["src"], "sport": f["sport"], "dst": f["dst"], "dport": f["dport"], "packets": len(f["rows"]),
                     "tls": 0, "quic": 0, "tag": f["class"], "pfcp_types": "-".join(map(str, f["types"])),
                     "dirs": "".join(map(str, f["dirs"]))})
    meta = pd.DataFrame(recs)
    np.save(out / "sage5g_pfcp.npy", X.reshape(len(keep), 40, 40))
    meta.to_csv(out / "sage5g_pfcp.csv", index=False)
    pd.DataFrame(report).to_json(out / "sage5g_pfcp_build_report.json", orient="records", indent=1)
    print("kept", meta["class"].value_counts().to_dict(), "hosts", meta[meta["class"] == "Benign"].src.value_counts().to_dict())


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
