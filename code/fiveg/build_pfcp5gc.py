"""Build the `pfcp5gc` run (5GC PFCP Intrusion Detection Dataset, Zenodo 7888347, CC-BY-4.0) in the `pfcp` layout.

Vantage point: UPF.pcap of each test (what the UPF receives and sends on N4). Labelling per PFCP message:
  * requests sent by the malicious SMF are identified in that test's MSMF.pcap (the attacker's own capture), matched
    in UPF.pcap by the exact PFCP message bytes plus source/destination. In the Deletion and Modification tests the
    attacker SPOOFS the legitimate SMF's address (172.21.0.107), so source IP cannot label them;
  * UPF responses take the label of the most recent earlier request from the same peer with the sequence number
    they echo (TS 29.244 7.2.2.2; the attacker reuses sequence numbers, so 'most recent' is needed); a response with
    no earlier request in the capture is dropped;
  * everything else on N4 is Benign (heartbeats, association, legitimate sessions).
Messages are grouped per (unordered endpoint pair, label) into windows of up to 5 consecutive messages (30 s gap
cut), so a window never mixes labels. One capture = one test (4 tests, each with its own benign traffic).

  python build_pfcp5gc.py <zenodo_unzipped_dir> <out_dir>
Writes <out_dir>/pfcp5gc.npy [N, 40, 40] uint8 and pfcp5gc.csv in the earlier flows' metadata format.
"""
import collections
import struct
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import convert as C  # noqa: E402

TESTS = {  # folder prefix -> class name
    "20221310_PFCP_PFCP_Sess_Deletion_DoS": "DelDoS",
    "20221005_PFCP_Sess_Establishment_DoS": "EstDoS",
    "20221101_PFCP_PFCP_Sess_Modification_DoS_DROP": "ModDoS_DROP",
    "20221122_PFCP_PFCP_Sess_Modification_DoS_DUPL": "ModDoS_DUPL",
}
REQUEST_TYPES = {1, 5, 7, 50, 52, 54, 56}  # heartbeat, association setup/update/release... session est/mod/del/report
CAP_PER_CLASS = 10000


def pfcp_messages(path):
    for ts, ip in C.packets(path):
        p = C.parse_ip(ip)
        if p is None or p["proto"] != 17 or C.PFCP_PORT not in (p["sport"], p["dport"]):
            continue
        msg = bytes(ip[p["pay"]:p["total"]])
        if len(msg) < 8:
            continue
        yield ts, p, msg


def seq_of(msg):
    off = 12 if msg[0] & 1 else 4  # S flag: SEID present -> header is 16 octets, seq at 12..14
    return int.from_bytes(msg[off:off + 3], "big") if len(msg) >= off + 3 else -1


def build_test(folder, cls):
    pc = Path(folder) / "PCAP Files"
    attack_sig = collections.Counter()
    for ts, p, msg in pfcp_messages(pc / "MSMF.pcap"):
        if msg[1] in REQUEST_TYPES and p["dst"] == "172.21.0.110":
            attack_sig[(p["src"], p["dst"], msg)] += 1
    msgs = list(pfcp_messages(pc / "UPF.pcap"))
    labels = []
    last_req = {}  # (requester ip, seq) -> label of the most recent such request (single pass in capture order)
    for ts, p, msg in msgs:
        if msg[1] in REQUEST_TYPES:
            k = (p["src"], p["dst"], msg)
            lab = cls if attack_sig.get(k, 0) > 0 else "Benign"
            if lab == cls:
                attack_sig[k] -= 1
            last_req[(p["src"], seq_of(msg))] = lab
            labels.append(lab)
        else:
            labels.append(last_req.get((p["dst"], seq_of(msg)), "AMBIG"))  # response with no earlier request: dropped
    # windows per (endpoint pair, label)
    flows, open_ = [], {}
    for (ts, p, msg), lab in zip(msgs, labels):
        if lab == "AMBIG":
            continue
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
    n_amb = sum(l == "AMBIG" for l in labels)
    return flows, n_amb, collections.Counter(labels)


def main(src, out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    all_flows, report = [], []
    for folder in sorted(Path(src).glob("PFCP*/20*")):
        cls = next(v for k, v in TESTS.items() if folder.name.startswith(k))
        flows, n_amb, counts = build_test(folder, cls)
        cap = folder.name
        for f in flows:
            f["capture"] = cap
        all_flows += flows
        report.append({"capture": cap, "class": cls, "messages": dict(counts), "ambiguous_dropped": n_amb,
                       "windows": dict(collections.Counter(f["class"] for f in flows))})
        print(report[-1], flush=True)
    rng = np.random.default_rng(0)
    by_class = collections.defaultdict(list)
    for i, f in enumerate(all_flows):
        by_class[f["class"]].append(i)
    keep = sorted(j for idx in by_class.values() for j in (rng.choice(idx, CAP_PER_CLASS, replace=False) if len(idx) > CAP_PER_CLASS else idx))
    X = np.zeros((len(keep), C.PACKETS, C.ROW), np.uint8)
    recs = []
    for n, i in enumerate(keep):
        f = all_flows[i]
        X[n, :len(f["rows"])] = np.stack(f["rows"])
        recs.append({"class": f["class"], "capture": f["capture"], "flow_id": i, "ts_first": f["ts_first"], "proto": 17,
                     "src": f["src"], "sport": f["sport"], "dst": f["dst"], "dport": f["dport"], "packets": len(f["rows"]),
                     "tls": 0, "quic": 0, "tag": f["class"], "pfcp_types": "-".join(map(str, f["types"])),
                     "dirs": "".join(map(str, f["dirs"]))})
    meta = pd.DataFrame(recs)
    np.save(out / "pfcp5gc.npy", X.reshape(len(keep), 40, 40))
    meta.to_csv(out / "pfcp5gc.csv", index=False)
    pd.DataFrame(report).to_json(out / "pfcp5gc_build_report.json", orient="records", indent=1)
    avail = collections.Counter(f["class"] for f in all_flows)
    print("available", dict(avail), "kept", meta["class"].value_counts().to_dict())


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
