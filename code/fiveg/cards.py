"""Dataset cards (datasets/cards/<run>.md) from flow metadata plus hand-written notes. Run from bigidea/.
  python code/fiveg/cards.py <flows_dir> [<flows_dir> ...]
"""
import datetime as dt
import sys
from pathlib import Path

import pandas as pd

NOTES = {
    "pfcp5gc": dict(src="5GC PFCP Intrusion Detection Dataset (Amponis et al., MOCAST 2023); Zenodo record 7888347, DOI 10.21227/e0gj-ev03", lic="CC-BY-4.0 (Zenodo API)", layout="pfcp (UPF.pcap vantage, N4)",
                    risks="Attack messages are spoofed with the legitimate SMF's IP (172.21.0.107) in the Deletion and Modification tests; labels come from byte matching against the attacker's own capture (MSMF.pcap), not from IPs. Benign PFCP is mostly heartbeats and a few sessions from one SMF: little benign diversity. Each attack class lives in one 4-hour capture with its own benign traffic.",
                    hostdisjoint="borderline (H>=20 flows = 3; PFCP 'hosts' are CP/UP nodes, not users)"),
    "sage5g_pfcp": dict(src="5G-Attacks (github clem272001/5G-Attacks @9d0dac9), used by SAGE-5GC (Manca et al., arXiv 2602.03596)", lic="Apache-2.0", layout="pfcp, binary (Benign vs Attack)",
                        risks="The authors' labels mark PFCP attacks by ip.hdr_len > 20 (the attack tool adds IPv4 options) plus filename: a header artefact defines ground truth. The pfcp layout strips the IP header, so no model sees it. Deletion/Modification/PDN0 have 8-22 windows: merged into 'Attack'. Two capture sessions (Dataset_2, Dataset_3).",
                        hostdisjoint="feasible (H=22)"),
    "nidd": dict(src="5G-NIDD (Samarakoon et al., IEEE Dataport 10.21227/xtep-hv36); open copy Fairdata/Etsin 9d13ef28-2ca7-44b0-9950-225359afac65", lic="CC-BY-4.0", layout="inner (GTP-U decapsulated; threat model T-UE); BS2 only (amendment D-3)",
                 risks="Real 5G testbed (Nokia RAN, Oulu) but every attack type is its own capture session with its own benign background, so capture identity predicts the class. Few attack source IPs (4 in the kept flows), so attacker identity is a shortcut under random splits. The hping3 --rand-source ICMP flood collapses to 1 flow under 5-tuple keys (ICMPFlood dropped). Labels from a 5-tuple join to Argus CSVs whose timestamps are truncated.",
                 hostdisjoint="feasible (see H below; E3 rule gdro)"),
    "5gad2022": dict(src="5GAD-2022 (Coldwell et al., Globecom Wkshps 2022), github IdahoLabResearch/5GAD, DOI 10.11578/dc.20220811.1", lic="MIT", layout="outer (earlier convention; attacks are loopback SBI HTTP)",
                     risks="Simulated free5GC testbed with a fixed IP plan; attacks captured in separate sessions; normal traffic from 1-2 UEs. Capture-window and environment shortcuts likely.", hostdisjoint="feasible by count (H=18) but hosts are NFs/servers"),
    "mcfp": dict(src="MCFP (Stratosphere)", lic="see CNS-29", layout="outer", risks="benign dominated by one host (91%)", hostdisjoint="H=5 (3<=H<10)"),
    "mcfp_strict": dict(src="MCFP strict subset (flows the infected host starts)", lic="see CNS-29", layout="outer", risks="as MCFP", hostdisjoint="H=5"),
    "iot23": dict(src="IoT-23", lic="see CNS-29", layout="outer", risks="one benign host 80% of benign flows", hostdisjoint="H=9"),
    "tii_ssrc23": dict(src="TII-SSRC-23", lic="see CNS-29", layout="outer", risks="819 benign flows only", hostdisjoint="H=3"),
    "ciciot2022": dict(src="CICIoT2022", lic="see CNS-29", layout="outer", risks="time split collapses to 57.2 macro-F1 (CNS-29)", hostdisjoint="H=46"),
    "ustc": dict(src="USTC-TFC2016", lic="see CNS-29", layout="outer", risks="'first-packet TTL = 32 means benign' separates benign with 100% accuracy (CNS-29); benign src varies per flow", hostdisjoint="infeasible (no host with >= 20 benign flows)"),
}


def card(name, mm):
    n = NOTES.get(name, {})
    b = mm["class"].isin(["Benign", "Normal"])
    hc = mm[b].src.value_counts()
    caps = mm.groupby("capture").agg(classes=("class", lambda x: ",".join(sorted(set(x)))), n=("class", "size"),
                                     t0=("ts_first", "min"), t1=("ts_first", "max"))
    sep = all("," not in c for c in caps.classes)
    ts = lambda s: pd.to_datetime(s, unit="s").dt.strftime("%Y-%m-%d %H:%M")
    caps = caps.assign(t0=ts(caps.t0), t1=ts(caps.t1))
    span = f"{dt.datetime.fromtimestamp(mm.ts_first.min(), dt.UTC):%Y-%m-%d} to {dt.datetime.fromtimestamp(mm.ts_first.max(), dt.UTC):%Y-%m-%d}"
    lines = [f"# Dataset card: {name}", "", f"- Source: {n.get('src', '')}", f"- Licence: {n.get('lic', '')}", f"- Layout: {n.get('layout', '')}",
             f"- Flows (after cap of 10,000 per class): {len(mm)}", f"- Classes: {mm['class'].value_counts().to_dict()}",
             (f"- Distinct benign source hosts: {hc.size} (with >= 20 flows: {(hc >= 20).sum()}; largest host share {hc.iloc[0] / max(b.sum(), 1):.1%})" if b.any() else "- Benign: none"),
             f"- Distinct attack source hosts: {mm[~b].src.nunique()}",
             f"- Capture sessions: {mm.capture.nunique()}; time span {span}",
             f"- Attacks captured in separate sessions (every capture holds one class): {'yes' if sep else 'no (mixed captures exist)'}",
             f"- IP protocols (flows): {mm.proto.value_counts().to_dict()}",
             f"- Flows with >= 5 packets: {(mm.packets >= 5).mean():.1%}",
             f"- Host-disjoint evaluation: {n.get('hostdisjoint', '')}", f"- Known shortcut risks: {n.get('risks', '')}", "",
             "## Captures", "", caps.to_markdown()]
    Path(f"datasets/cards/{name}.md").write_text("\n".join(lines) + "\n")
    print(name, len(mm), "separate" if sep else "mixed")


def main(dirs):
    Path("datasets/cards").mkdir(parents=True, exist_ok=True)
    for d in map(Path, dirs):
        for f in sorted(d.glob("*.csv")):
            if f.stem == "classes":
                continue
            m = pd.read_csv(f, keep_default_na=False, low_memory=False)
            card(f.stem, m)
            if "strict" in m:
                k = m[m.strict == 1]
                s = k["class"].value_counts()
                card(f.stem + "_strict", k[k["class"].isin(s[s >= 100].index)])


if __name__ == "__main__":
    main(sys.argv[1:])
