"""Phase M verification harness: forge M on real packets, re-parse with an independent parser (scapy), check validity
and that nothing outside M changed.

PFCP (T-SMF): every PFCP message of the given captures, grouped in 5-message windows per conversation as in the
pfcp layout; attacks (b) random valid values and (a) donor copy from benign windows of the same capture.
Per forged packet we check, with scapy:
  - IPv4 header checksum valid, UDP checksum valid (scapy recomputation equals the field), UDP length unchanged;
  - PFCP parses, version 1, message type and S flag unchanged, Message Length == len(message) - 4;
  - request/response matching preserved: in every window, a response whose sequence number equalled a request's
    before the attack still equals it after (TS 29.244 6.4);
  - byte diff: (original XOR forged) has no bit outside M in the PFCP message, and outside the PFCP message only the
    UDP checksum bytes may differ.
GTP-U (T-gNB): every G-PDU in the given captures, outer IPv4 ID/TTL/UDP checksum and (S=1) GTP sequence randomised;
checked: IPv4 checksum, UDP checksum, GTP-U parse (version 1, type 0xFF, TEID and length unchanged), inner packet
byte-identical.

  python verify_m.py OUT.json pfcp:<pcap> [pfcp:<pcap> ...] [gtpu:<pcap> ...]
"""
import json
import struct
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import convert as C  # noqa: E402
import mutable5g as M5  # noqa: E402

from scapy.all import IP, UDP, raw  # noqa: E402
from scapy.contrib.pfcp import PFCP  # noqa: E402,F401
from scapy.contrib.gtp import GTP_U_Header  # noqa: E402


def ip_ok(pkt):
    p = IP(raw(pkt))
    c = p.chksum
    del p.chksum
    return IP(raw(p)).chksum == c


def udp_ok(b):
    p = IP(b)
    c = p[UDP].chksum
    if c == 0:
        return True
    q = IP(b)
    del q[UDP].chksum
    return IP(raw(q))[UDP].chksum == c


def pfcp_windows(path):
    msgs = []
    for ts, ip in C.packets(path):
        p = C.parse_ip(ip)
        if p is None or p["version"] != 4 or p["proto"] != 17 or C.PFCP_PORT not in (p["sport"], p["dport"]):
            continue
        msgs.append((ts, bytes(ip), p))
    wins, open_ = [], {}
    for k, (ts, ip, p) in enumerate(msgs):
        key = tuple(sorted([(p["src"], p["sport"]), (p["dst"], p["dport"])]))
        w = open_.get(key)
        if w is None or len(w) >= 5:
            w = []
            wins.append(w)
            open_[key] = w
        w.append(k)
    return msgs, wins


def rows_of(msgs, win):
    R = np.zeros((1, 5, 320), np.uint8)
    for j, k in enumerate(win):
        ip, p = msgs[k][1], msgs[k][2]
        m = ip[p["pay"]:p["total"]][:320]
        R[0, j, :len(m)] = np.frombuffer(m, np.uint8)
    return R


MAX_WINDOWS = 3000  # random sample of windows per capture and attack (scapy is slow); the sample size is reported


def check_pfcp(path, rng, attack, donors=None):
    msgs, wins = pfcp_windows(path)
    total_windows = len(wins)
    if len(wins) > MAX_WINDOWS:
        wins = [wins[i] for i in sorted(rng.choice(len(wins), MAX_WINDOWS, replace=False))]
    stats = dict(packets=0, ip_ok=0, udp_ok=0, parse_ok=0, type_ok=0, len_ok=0, diff_outside_M=0, diff_outside_pfcp=0,
                 echo_pairs=0, echo_kept=0, changed=0, windows=len(wins), windows_total=total_windows, donor_missing=0)
    for win in wins:
        R = rows_of(msgs, win)
        if attack == "b":
            F = M5.pfcp_forge_random(R, rng)
        else:
            F, has = M5.pfcp_forge_donor(R, donors, rng)
            if not has[0]:
                stats["donor_missing"] += 1
                continue
        bits = M5.pfcp_m_bits(R)
        before, after = {}, {}
        for j, k in enumerate(win):
            ts, ip, p = msgs[k]
            msg = bytearray(ip[p["pay"]:p["total"]])
            n = min(len(msg), 320)
            msg[:n] = F[0, j, :n].tobytes()
            forged = M5.rewrite_pfcp_packet(ip, p["l4"], p["total"], bytes(msg))
            stats["packets"] += 1
            stats["changed"] += forged != ip
            d = np.frombuffer(bytes(a ^ b for a, b in zip(ip, forged)), np.uint8)
            pay = d[p["pay"]:p["total"]]
            mb = np.zeros(len(pay), np.uint8)
            mb[:min(len(pay), 320)] = bits[0, j, :min(len(pay), 320)]
            stats["diff_outside_M"] += bool((pay & ~mb).any())
            outside = np.concatenate([d[:p["l4"] + 6], d[p["l4"] + 8:p["pay"]]])
            stats["diff_outside_pfcp"] += bool(outside.any())
            try:
                pk = IP(forged)
                stats["ip_ok"] += ip_ok(pk)
                stats["udp_ok"] += udp_ok(forged)
                pf = pk[PFCP]
                stats["parse_ok"] += 1
                stats["type_ok"] += int(pf.message_type == ip[p["pay"] + 1] and pf.S == (ip[p["pay"]] & 1) and pf.version == 1)
                stats["len_ok"] += int(pf.length == len(msg) - 4)
            except Exception:
                pass
            s0, s1 = msg, ip[p["pay"]:p["total"]]
            off = 12 if s1[0] & 1 else 4
            before[j] = (s1[1], int.from_bytes(s1[off:off + 3], "big"))
            after[j] = (s1[1], int.from_bytes(bytes(s0[off:off + 3]), "big"))
        for a in before:
            for b in before:
                if a < b and before[a][0] in M5.REQUEST_TYPES and before[b][0] == before[a][0] + 1 and before[a][1] == before[b][1]:
                    stats["echo_pairs"] += 1
                    stats["echo_kept"] += after[a][1] == after[b][1]
    return stats


def benign_donors(path):
    msgs, wins = pfcp_windows(path)
    wins = wins[:20000]
    return np.concatenate([rows_of(msgs, w) for w in wins]) if wins else np.zeros((0, 5, 320), np.uint8)


def check_gtpu(path, rng):
    stats = dict(packets=0, ip_ok=0, udp_ok=0, parse_ok=0, gtp_fields_ok=0, inner_identical=0, diff_outside_M=0)
    for ts, ip in C.packets(path):
        p = C.parse_ip(ip)
        if p is None or p["version"] != 4:
            continue
        g = C.gtpu_inner(ip, p)
        if g is None or g[0] is None:
            continue
        b = bytearray(ip)
        ihl, l4 = p["ihl"], p["l4"]
        b[4:6] = int(rng.integers(0, 65536)).to_bytes(2, "big")
        b[8] = int(rng.integers(32, 256))
        b[10:12] = b"\0\0"
        b[10:12] = (0xFFFF - M5.ones_complement_sum(bytes(b[:ihl]))).to_bytes(2, "big")
        gh = l4 + 8
        mbits = np.zeros(len(b), np.uint8)
        for o in (4, 5, 8, 10, 11, l4 + 6, l4 + 7):
            mbits[o] = 0xFF
        if b[gh] & 0x02:
            seq = (int.from_bytes(b[gh + 8:gh + 10], "big") + int(rng.integers(1, 65536))) % 65536
            b[gh + 8:gh + 10] = seq.to_bytes(2, "big")
            mbits[gh + 8:gh + 10] = 0xFF
        if b[l4 + 6:l4 + 8] != b"\0\0":
            b[l4 + 6:l4 + 8] = M5.udp_checksum_v4(bytes(b), l4, p["total"]).to_bytes(2, "big")
        forged = bytes(b)
        stats["packets"] += 1
        d = np.frombuffer(bytes(x ^ y for x, y in zip(ip, forged)), np.uint8)
        stats["diff_outside_M"] += bool((d & ~mbits[:len(d)]).any())
        try:
            pk = IP(forged)
            stats["ip_ok"] += ip_ok(pk)
            stats["udp_ok"] += udp_ok(forged)
            gt = pk[GTP_U_Header]
            stats["parse_ok"] += 1
            stats["gtp_fields_ok"] += int(gt.version == 1 and gt.gtp_type == 255 and gt.teid == g[1] and gt.length == struct.unpack("!H", ip[gh + 2:gh + 4])[0])
        except Exception:
            pass
        stats["inner_identical"] += C.gtpu_inner(forged, C.parse_ip(forged))[0] == g[0]
    return stats


def main(out, specs):
    rng = np.random.default_rng(0)
    res = []
    for spec in specs:
        kind, path = spec.split(":", 1)
        if kind == "pfcp":
            donors = benign_donors(path)
            for attack in ("b", "a"):
                s = check_pfcp(path, rng, attack, donors)
                res.append({"file": path, "kind": kind, "attack": attack, **s})
                print(res[-1], flush=True)
        else:
            s = check_gtpu(path, rng)
            res.append({"file": path, "kind": kind, "attack": "b", **s})
            print(res[-1], flush=True)
    Path(out).write_text(json.dumps(res, indent=1, default=int))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
