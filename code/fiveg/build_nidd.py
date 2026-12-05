"""Build the `nidd` run (5G-NIDD, Fairdata/Etsin 9d13ef28-..., CC BY 4.0) in the `inner` layout (GTP-U decapsulated;
threat model T-UE: malware on a UE controls only the inner packet).

Input: the per-session pcapng WITH the GTP layer (BS1.zip, BS2.zip: one file per attack session per base station) and
the per-session Argus CSVs (BS[X]_each_attack_csv) that carry the labels (last three columns: Label, Attack Type,
Attack Tool). Labelling: a flow takes the Attack Type of the Argus flow(s) with the same protocol and unordered
endpoint pair (addresses + ports) in the same session file; if that key carries several labels the flow is dropped as
ambiguous (Argus StartTime was truncated to mm:ss.s in the release, so time cannot disambiguate reliably). Flows with
no Argus match are dropped. Class = Attack Type (Benign, UDPFlood, HTTPFlood, SlowrateDoS, SYNFlood, ICMPFlood, SYNScan,
TCPConnectScan, UDPScan); classes with < 100 flows dropped (ICMPFlood: the hping3 --rand-source flood collapses to ~1
flow per session under 5-tuple keys); capped at 10,000 flows per class as for every run.

  python build_nidd.py <dir with BS1/ BS2/ pcapng dirs> <csv dir> <out_dir>
"""
import collections
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import convert as C  # noqa: E402

PROTO = {"tcp": 6, "udp": 17, "icmp": 1, "ipv6-icmp": 58, "icmp6": 58, "sctp": 132}
CAP = 10000


SERVICES = {"http": 80, "https": 443, "ssh": 22, "domain": 53, "ntp": 123, "bootps": 67, "bootpc": 68, "mdns": 5353,
            "ftp": 21, "telnet": 23, "smtp": 25, "pop3": 110, "imap": 143, "snmp": 161, "netbios-ns": 137,
            "netbios-dgm": 138, "netbios-ssn": 139, "microsoft-ds": 445, "isakmp": 500, "syslog": 514}


def port(v, proto="tcp"):
    """Argus prints well-known ports as service names (e.g. 'http'); resolve them (table, then /etc/services)."""
    v = str(v).strip()
    if not v or v == "nan":
        return 0
    try:
        return int(v, 16) if v.startswith("0x") else int(float(v))
    except ValueError:
        if v in SERVICES:
            return SERVICES[v]
        import socket
        try:
            return socket.getservbyname(v, proto)
        except OSError:
            return -1  # unresolvable name: never matches


def labels_of(csv):
    m = pd.read_csv(csv, low_memory=False)
    atk = m.columns[-2]
    lab = collections.defaultdict(set)
    for p, s, sp, d, dp, a in zip(m.Proto, m.SrcAddr, m.Sport, m.DstAddr, m.Dport, m[atk]):
        pr = PROTO.get(str(p).strip().lower())
        if pr is None:
            continue
        if pr in (1, 58):
            sp = dp = 0
        pn = "udp" if pr == 17 else "tcp"
        key = (pr, *sorted([(str(s), port(sp, pn)), (str(d), port(dp, pn))]))
        lab[key].add(str(a))
    return lab


def session_name(p):
    s = re.sub(r"_?bs ?\d$", "", Path(p).stem.lower())   # SYNflood_BS2 -> synflood ; SYNFlood2 -> synflood
    return re.sub(r"[^a-z]", "", s)


def main(pcap_root, csv_root, out, canon_mode=""):
    """canon_mode 'canon': also write nidd_canon.npz, the canonical view of member N (PREREG Extension Z) for the same
    flows in the same order, with the record-level T_P / T_H attacks and their invariance check."""
    keep_rec = canon_mode in ("canon", "latency")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    csvs = {}
    for f in Path(csv_root).rglob("*.csv"):
        bs = "1" if "BS1" in str(f) else "2"
        csvs[(bs, session_name(f))] = f
    flows, report = [], []
    for pc in sorted(Path(pcap_root).rglob("*.pcap*")):
        if "GTP" in pc.parent.name.upper() and "REMOVED" in pc.parent.name.upper():
            continue
        bs = "1" if re.search(r"BS ?1", str(pc)) else "2"
        key = (bs, session_name(pc))
        if key not in csvs:
            print("no csv for", pc, key, flush=True)
            continue
        lab = labels_of(csvs[key])
        fl = C.assemble([str(pc)], "inner", keep_records=keep_rec)
        cnt = collections.Counter()
        for f in fl:
            pr = f["proto"]
            sp, dp = (0, 0) if pr in (1, 58) else (f["sport"], f["dport"])
            k = (pr, *sorted([(f["src"], sp), (f["dst"], dp)]))
            s = lab.get(k)
            if not s:
                cnt["unmatched"] += 1
                continue
            if len(s) > 1:
                cnt["ambiguous"] += 1
                continue
            f["class"] = next(iter(s))
            f["capture"] = f"BS{bs}__{pc.stem}"
            cnt[f["class"]] += 1
            flows.append(f)
        report.append({"file": str(pc), "csv": str(csvs[key]), **cnt})
        print(report[-1], flush=True)
    rng = np.random.default_rng(0)
    by = collections.defaultdict(list)
    for i, f in enumerate(flows):
        by[f["class"]].append(i)
    dropped = {c: len(v) for c, v in by.items() if len(v) < 100}  # as MIN_STRICT in the earlier pipeline
    for c in dropped:
        del by[c]
    print("classes dropped (< 100 flows):", dropped, flush=True)
    keep = sorted(j for idx in by.values() for j in (rng.choice(idx, CAP, replace=False) if len(idx) > CAP else idx))
    X, meta = C.to_arrays([flows[i] for i in keep], "", "", "inner")
    meta["class"] = [flows[i]["class"] for i in keep]
    meta["capture"] = [flows[i]["capture"] for i in keep]
    meta["tag"] = meta["class"]
    np.save(out / "nidd.npy", X)
    if keep_rec:
        import canon as K
        sel = [flows[i] for i in keep]
        recs = [(f.get("recs", []), f.get("icmp")) for f in sel]
        clean, att, viol = K.check_invariance(recs, [f["proto"] for f in sel], seed=0)
        np.savez_compressed(out / "nidd_canon.npz", clean=clean, **{f"{k}": v[0] for k, v in att.items()},
                            **{f"{k}_applied": v[1] for k, v in att.items()},
                            n_records=np.array([len(f.get("recs", [])) for f in sel]),
                            total_packets=np.array([f["n"] for f in sel]))
        if canon_mode == "latency":  # W16: packets until N's view is final vs F/B's min(5, n)
            fa = np.array([K.final_at(r, f["proto"], ic) for (r, ic), f in zip(recs, sel)])
            np.savez_compressed(out / "nidd_latency.npz", n_final=fa[:, 0], rows=fa[:, 1],
                                n_records=np.array([len(f.get("recs", [])) for f in sel]),
                                total_packets=np.array([f["n"] for f in sel]))
        print("canon invariance violations", viol, "applied", {k: int(v[1].sum()) for k, v in att.items()}, flush=True)
    meta.to_csv(out / "nidd.csv", index=False)
    pd.DataFrame(report).to_json(out / "nidd_build_report.json", orient="records", indent=1)
    b = meta["class"] == "Benign"
    print("available", {k: len(v) for k, v in by.items()}, "kept", meta["class"].value_counts().to_dict(),
          "benign hosts >=20", int((meta[b].src.value_counts() >= 20).sum()))


if __name__ == "__main__":
    main(*sys.argv[1:5])
