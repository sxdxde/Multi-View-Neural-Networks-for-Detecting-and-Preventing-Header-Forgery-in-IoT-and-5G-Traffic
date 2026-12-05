"""pcap/pcapng -> flow images for the 5G programme, in the earlier convention plus two 5G layouts.

Image convention (earlier project, CNS-29 sec. III): a flow's first 5 packets, 320 bytes each. Bytes 0-79 hold the
network + transport header (zero padded), bytes 80-319 the first 240 bytes of the transport payload. Link layer
removed. IPv4/IPv6 addresses and TCP/UDP/SCTP ports are zeroed (they stay in the metadata only).

Layouts (one is chosen per dataset run and used for every model):
  outer  the earlier convention applied to the outer packet. A GTP-U packet's GTP header and inner packet are payload;
         a PFCP message is UDP payload.
  inner  GTP-U (UDP 2152) packets are decapsulated: the image row is the INNER packet in the earlier convention and
         the flow key is the inner 5-tuple; TEID and the outer addresses go to metadata. Non-GTP packets as in outer.
  pfcp   PFCP (UDP 8805) messages only: row bytes 0-319 = the PFCP message from its first header byte (header + IEs),
         zero padded; outer IP/UDP dropped (kept in metadata). A PFCP "flow" is a window of up to 5 consecutive
         messages of one UDP conversation (SMF<->UPF association or attacker<->UPF), cut at 5 messages or a 30 s gap,
         because one association lasts for the whole capture.

Flow assembly (outer/inner): bidirectional 5-tuple (proto, unordered endpoint pair); a flow ends after 120 s idle, and
a TCP SYN without ACK after a FIN/RST starts a new flow. Only the first 5 packets are imaged; `packets` counts them.

  python convert.py --layout outer --label CLASS --capture NAME --out DIR file1.pcap [file2 ...]
Writes DIR/<capture>.npy (uint8 [N, 40, 40]) and DIR/<capture>.csv (metadata, one row per flow).
"""
import argparse
import ipaddress
import struct
import sys
from pathlib import Path

import dpkt
import numpy as np
import pandas as pd

PACKETS, ROW, HEADER = 5, 320, 80
PAYLOAD = ROW - HEADER
IDLE, PFCP_GAP = 120.0, 30.0
GTPU_PORT, PFCP_PORT = 2152, 8805
L4_PORTED = (6, 17, 132)  # TCP, UDP, SCTP: first 4 bytes are ports


# ---------------------------------------------------------------- reading

def packets(path):
    """Yield (ts, ip_bytes) from a pcap or pcapng file, any common link type; non-IP frames skipped."""
    with open(path, "rb") as f:
        magic = f.read(4)
        f.seek(0)
        reader = dpkt.pcapng.Reader(f) if magic == b"\x0a\x0d\x0d\x0a" else dpkt.pcap.Reader(f)
        lt = reader.datalink()  # dpkt's pcapng reader uses the first interface's link type for every packet
        for item in reader:
            ts, buf = item[0], item[1]
            ip = link_to_ip(lt, buf)
            if ip is not None:
                yield float(ts), ip


def link_to_ip(lt, buf):
    try:
        if lt == dpkt.pcap.DLT_EN10MB:
            eth_type, off = struct.unpack("!H", buf[12:14])[0], 14
            while eth_type in (0x8100, 0x88A8):  # VLAN tags
                eth_type, off = struct.unpack("!H", buf[off + 2:off + 4])[0], off + 4
            return buf[off:] if eth_type in (0x0800, 0x86DD) else None
        if lt == dpkt.pcap.DLT_LINUX_SLL:  # 113
            return buf[16:] if struct.unpack("!H", buf[14:16])[0] in (0x0800, 0x86DD) else None
        if lt == 276:  # LINUX_SLL2
            return buf[20:] if struct.unpack("!H", buf[0:2])[0] in (0x0800, 0x86DD) else None
        if lt in (dpkt.pcap.DLT_RAW, 101, 228, 229):
            return buf if buf and buf[0] >> 4 in (4, 6) else None
        if lt in (dpkt.pcap.DLT_NULL, dpkt.pcap.DLT_LOOP):  # BSD loopback: 4-byte family
            return buf[4:] if len(buf) > 4 and buf[4] >> 4 in (4, 6) else None
    except (struct.error, IndexError):
        return None
    return None


# ---------------------------------------------------------------- parsing

def parse_ip(ip):
    """dict with version, ihl (network header length), proto, l4 offset, l4 header length, src, dst, sport, dport,
    payload offset; None if malformed."""
    if len(ip) < 20:
        return None
    v = ip[0] >> 4
    if v == 4:
        ihl = (ip[0] & 15) * 4
        if ihl < 20 or len(ip) < ihl:
            return None
        proto = ip[9]
        total = min(struct.unpack("!H", ip[2:4])[0] or len(ip), len(ip))
        src, dst = str(ipaddress.IPv4Address(ip[12:16])), str(ipaddress.IPv4Address(ip[16:20]))
        frag = struct.unpack("!H", ip[6:8])[0] & 0x1FFF
    elif v == 6:
        if len(ip) < 40:
            return None
        ihl, proto = 40, ip[6]
        total = min(40 + struct.unpack("!H", ip[4:6])[0], len(ip))
        src, dst = str(ipaddress.IPv6Address(ip[8:24])), str(ipaddress.IPv6Address(ip[24:40]))
        frag = 0
    else:
        return None
    l4 = ihl
    if frag:
        l4h = 0
    elif proto == 6 and total >= l4 + 20:
        l4h = (ip[l4 + 12] >> 4) * 4
    elif proto == 17 and total >= l4 + 8:
        l4h = 8
    elif proto in (1, 58) and total >= l4 + 8:
        l4h = 8
    elif proto == 132 and total >= l4 + 12:
        l4h = 12
    else:
        l4h = 0
    sport = dport = 0
    if proto in L4_PORTED and l4h and not frag:
        sport, dport = struct.unpack("!HH", ip[l4:l4 + 4])
    return dict(version=v, ihl=ihl, proto=proto, l4=l4, l4h=l4h, total=total, src=src, dst=dst, sport=sport,
                dport=dport, pay=l4 + l4h)


def row_standard(ip, p):
    """320-byte row in the earlier convention, addresses and ports zeroed."""
    row = np.zeros(ROW, np.uint8)
    hdr = bytearray(ip[:min(p["pay"], p["total"])][:HEADER])
    if p["version"] == 4:
        hdr[12:20] = bytes(8)
    else:
        hdr[8:40] = bytes(32)
    if p["proto"] in L4_PORTED and p["l4h"]:
        a = p["l4"]
        if a + 4 <= len(hdr):
            hdr[a:a + 4] = bytes(4)
    row[:len(hdr)] = np.frombuffer(bytes(hdr), np.uint8)
    pay = ip[p["pay"]:p["total"]][:PAYLOAD]
    row[HEADER:HEADER + len(pay)] = np.frombuffer(pay, np.uint8)
    return row


def gtpu_inner(ip, p):
    """(inner_ip_bytes, teid, msg_type) for a GTP-U G-PDU in UDP 2152, else None (TS 29.281 sec. 5.1-5.2)."""
    if p["proto"] != 17 or GTPU_PORT not in (p["sport"], p["dport"]):
        return None
    g = ip[p["pay"]:p["total"]]
    if len(g) < 8 or g[0] >> 5 != 1:
        return None
    flags, mtype = g[0], g[1]
    teid = struct.unpack("!I", g[4:8])[0]
    off = 8
    if flags & 0x07:  # E, S or PN set: 4 more octets (seq 2, N-PDU 1, next ext type 1)
        if len(g) < 12:
            return None
        nxt, off = g[11], 12
        while flags & 0x04 and nxt:  # extension header chain: length in 4-octet units, last octet = next type
            if off >= len(g):
                return None
            n = g[off] * 4
            if n == 0 or off + n > len(g):
                return None
            nxt, off = g[off + n - 1], off + n
    if mtype != 0xFF:  # only G-PDUs carry an inner packet
        return (None, teid, mtype)
    inner = g[off:]
    return (inner, teid, mtype) if inner and inner[0] >> 4 in (4, 6) else (None, teid, mtype)


# ---------------------------------------------------------------- flows

def assemble(files, layout, keep_records=False):
    """List of flows: dict(meta..., rows=[...up to 5 rows], n=packet count). keep_records: also f["recs"], the first
    canon.RMAX packets as (direction, tcp flags, seq, payload[:canon.PAYMAX]) and f["icmp"] (type, code) per packet,
    for the canonical view of member N (PREREG Extension Z)."""
    flows, open_ = [], {}
    for path in files:
        for ts, ip in packets(path):
            p = parse_ip(ip)
            if p is None:
                continue
            meta = {}
            if layout == "inner":
                g = gtpu_inner(ip, p)
                if g is not None:
                    meta = {"teid": g[1], "gtp_type": g[2], "outer_src": p["src"], "outer_dst": p["dst"]}
                    if g[0] is None:
                        continue  # GTP-U signalling (echo, error indication, end marker): not a user packet
                    ip = g[0]
                    p = parse_ip(ip)
                    if p is None:
                        continue
            if layout == "pfcp":
                if p["proto"] != 17 or PFCP_PORT not in (p["sport"], p["dport"]):
                    continue
                msg = ip[p["pay"]:p["total"]]
                if len(msg) < 4:
                    continue
                row = np.zeros(ROW, np.uint8)
                row[:min(len(msg), ROW)] = np.frombuffer(msg[:ROW], np.uint8)
                meta = {"pfcp_type": msg[1], "pfcp_s": msg[0] & 1, "pfcp_len": len(msg)}
            else:
                row = row_standard(ip, p)
            a, b = (p["src"], p["sport"]), (p["dst"], p["dport"])
            key = (p["proto"], *sorted([a, b]))
            f = open_.get(key)
            tcp_flags = ip[p["l4"] + 13] if p["proto"] == 6 and p["l4h"] else 0
            new = f is None or ts - f["ts_last"] > (PFCP_GAP if layout == "pfcp" else IDLE)
            if layout == "pfcp" and f is not None and f["n"] >= PACKETS:
                new = True
            if not new and p["proto"] == 6 and f["closed"] and tcp_flags & 0x02 and not tcp_flags & 0x10:
                new = True
            if new:
                f = {"ts_first": ts, "ts_last": ts, "proto": p["proto"], "src": p["src"], "sport": p["sport"],
                     "dst": p["dst"], "dport": p["dport"], "rows": [], "n": 0, "closed": False, "file": Path(path).name,
                     "dirs": [], **{k: v for k, v in meta.items() if k in ("teid", "outer_src", "outer_dst")}}
                flows.append(f)
                open_[key] = f
            f["ts_last"] = ts
            f["n"] += 1
            if p["proto"] == 6 and tcp_flags & 0x05:
                f["closed"] = True
            if keep_records and len(f.setdefault("recs", [])) < 64:
                d = 0 if (p["src"], p["sport"]) == (f["src"], f["sport"]) else 1
                pay = bytes(ip[p["pay"]:p["total"]][:1500]) if p["l4h"] else b""
                if p["proto"] == 6 and p["l4h"]:
                    f["recs"].append((d, ip[p["l4"] + 13], struct.unpack("!I", ip[p["l4"] + 4:p["l4"] + 8])[0], pay))
                else:
                    f["recs"].append((d, 0, 0, pay))
                if p["proto"] in (1, 58):
                    f.setdefault("icmp", []).append((ip[p["l4"]], ip[p["l4"] + 1]) if p["l4h"] else (0, 0))
            if len(f["rows"]) < PACKETS:
                f["rows"].append(row)
                f["dirs"].append(0 if (p["src"], p["sport"]) == (f["src"], f["sport"]) else 1)
                if layout == "pfcp":
                    f.setdefault("pfcp_types", []).append(meta["pfcp_type"])
    return flows


def tls_quic(rows):
    tls = any(r[HEADER] in (0x16, 0x17) and r[HEADER + 1] == 3 for r in rows)
    return int(tls), 0


def to_arrays(flows, label, capture, layout):
    X = np.zeros((len(flows), PACKETS, ROW), np.uint8)
    recs = []
    for i, f in enumerate(flows):
        for j, r in enumerate(f["rows"]):
            X[i, j] = r
        tls, quic = tls_quic(f["rows"]) if layout != "pfcp" else (0, 0)
        rec = {"class": label, "capture": capture, "flow_id": i, "ts_first": f["ts_first"], "proto": f["proto"],
               "src": f["src"], "sport": f["sport"], "dst": f["dst"], "dport": f["dport"], "packets": len(f["rows"]),
               "total_packets": f["n"], "tls": tls, "quic": quic, "file": f["file"],
               "dirs": "".join(map(str, f["dirs"]))}
        for k in ("teid", "outer_src", "outer_dst"):
            if k in f:
                rec[k] = f[k]
        if layout == "pfcp":
            rec["pfcp_types"] = "-".join(map(str, f.get("pfcp_types", [])))
        recs.append(rec)
    return X.reshape(len(flows), 40, 40), pd.DataFrame(recs)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--layout", choices=["outer", "inner", "pfcp"], required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--capture", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("files", nargs="+")
    a = ap.parse_args(argv)
    flows = assemble(a.files, a.layout)
    X, meta = to_arrays(flows, a.label, a.capture, a.layout)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / f"{a.capture}.npy", X)
    meta.to_csv(out / f"{a.capture}.csv", index=False)
    full = int((meta["packets"] >= 5).sum()) if len(meta) else 0
    print(f"{a.capture}: {len(meta)} flows ({full} with 5 packets) from {len(a.files)} file(s)")


if __name__ == "__main__":
    main()
