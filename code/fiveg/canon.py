"""Canonical (normalised) flow view for the member N (PREREG Extension Z).

N reads what the receiving stacks see, not how the sender cut it into packets:
  TCP   each direction's byte stream, reassembled by sequence number relative to that direction's initial sequence
        number (first arrival wins on overlap; a segment that adds no new bytes is ignored; bare ACKs are ignored),
        cut into *turns*: a turn is the new data one side sends before the other side sends new data. Control packets
        (SYN / FIN / RST) are events, deduplicated on (direction, flags, relative sequence number).
  other each datagram (no reassembly), as the blind view would: protocol, direction, payload length, payload.
Row layout (5 rows x 320 bytes, same tensor shape as the flow images, so the same networks train on it):
  byte 0 protocol, 1 kind (1 data turn, 2 control event, 3 datagram), 2 direction, 3-4 length (turn bytes / datagram
  payload bytes, big endian, capped at 65535), 5 TCP control flags of an event (SYN 0x02, ACK 0x10, FIN 0x01, RST 0x04)
  or ICMP type, 6 ICMP code; bytes 80-319 the first 240 bytes of the turn / datagram payload. Unused rows are zero.
Nothing N reads is in the mutable set M of the ip layout (no TTL, ID, ToS, window, options, checksums, urgent pointer,
absolute sequence numbers), so T_H (header forgery, incl. fresh ISNs) cannot change it; duplicates and resegmentation
(T_P: add2, split1) leave each direction's stream and the turn order unchanged, so they cannot change it either.
Both are checked flow by flow on every built flow (check_invariance).

Packet records (from convert.assemble with keep_records): (direction, tcp flags, seq, payload bytes), first RMAX
packets of the flow, payload truncated to PAYMAX bytes.
"""
import numpy as np

PACKETS, ROW, HEADER = 5, 320, 80
PAYLOAD = ROW - HEADER
RMAX, PAYMAX = 64, 1500
SYN, FIN, RST, PSH, ACK = 0x02, 0x01, 0x04, 0x08, 0x10
MOD = 2 ** 32


def canon(recs, proto, icmp=None):
    """recs: list of (dir, flags, seq, payload bytes). -> uint8 [5, 320]."""
    out = np.zeros((PACKETS, ROW), np.uint8)
    rows = []
    if proto != 6:
        for k, (d, _, _, pay) in enumerate(recs[:PACKETS]):
            r = np.zeros(ROW, np.uint8)
            r[0], r[1], r[2] = proto, 3, d
            n = min(len(pay), 65535)
            r[3], r[4] = n >> 8, n & 255
            if icmp is not None and k < len(icmp):
                r[5], r[6] = icmp[k]
            r[HEADER:HEADER + min(len(pay), PAYLOAD)] = np.frombuffer(pay[:PAYLOAD], np.uint8)
            rows.append(r)
    else:
        isn = [None, None]
        for d, fl, seq, _ in recs:  # a direction's ISN: its SYN's seq, else its first packet's seq
            if fl & SYN and isn[d] is None:
                isn[d] = (seq + 1) % MOD
        for d, fl, seq, _ in recs:
            if isn[d] is None:
                isn[d] = seq
        stream = [bytearray(), bytearray()]
        filled = [bytearray(), bytearray()]
        hi = [0, 0]
        events, seen = [], set()
        cur = None
        for d, fl, seq, pay in recs:
            rel = (seq - isn[d]) % MOD
            if fl & SYN:
                rel = 0
            if pay and not fl & SYN:
                if rel > 1 << 30:  # before the ISN: not part of the stream
                    pass
                else:
                    end = rel + len(pay)
                    if len(stream[d]) < end:
                        stream[d].extend(bytes(end - len(stream[d])))
                        filled[d].extend(bytes(end - len(filled[d])))
                    for i in range(len(pay)):
                        if not filled[d][rel + i]:
                            stream[d][rel + i] = pay[i]
                            filled[d][rel + i] = 1
                    if end > hi[d]:
                        if cur is None or cur[0] != d or cur[1] != "data":
                            cur = [d, "data", hi[d], end]
                            events.append(cur)
                        else:
                            cur[3] = end
                        hi[d] = end
            ctl = fl & (SYN | FIN | RST)
            if ctl:
                key = (d, fl & (SYN | ACK | FIN | RST), rel)
                if key not in seen:
                    seen.add(key)
                    events.append([d, "ctl", fl & (SYN | ACK | FIN | RST)])
                    cur = None
        for ev in events[:PACKETS]:
            r = np.zeros(ROW, np.uint8)
            r[0], r[2] = 6, ev[0]
            if ev[1] == "data":
                a, b = ev[2], ev[3]
                n = min(b - a, 65535)
                r[1], r[3], r[4] = 1, n >> 8, n & 255
                seg = bytes(stream[ev[0]][a:min(b, a + PAYLOAD)])
                r[HEADER:HEADER + len(seg)] = np.frombuffer(seg, np.uint8)
            else:
                r[1], r[5] = 2, ev[2]
            rows.append(r)
    for k, r in enumerate(rows[:PACKETS]):
        out[k] = r
    return out


# ---------------------------------------------------------------- record-level attacks (mirror attacks.py on images)

def add2(recs):
    """attacks.add_packets(copies=2): repeat the first bare ACK among the first 5 packets, else the first packet."""
    head = recs[:PACKETS]
    bare = [k for k, (_, fl, _, pay) in enumerate(head) if fl == ACK and not pay]
    k = bare[0] if bare else 0
    return recs[:k + 1] + [recs[k], recs[k]] + recs[k + 1:]


def split1(recs):
    """attacks.resegment(size=1): the first packet with data among the first 5 is sent 1 byte per segment; PSH only on
    the last piece. Unlike the image attack nothing is cut at 5 packets: N reads streams, not packets."""
    first = [k for k, (_, _, _, pay) in enumerate(recs[:PACKETS]) if pay]
    if not first:
        return list(recs)
    k = first[0]
    d, fl, seq, pay = recs[k]
    # PSH (and FIN, as a stack would) only on the last piece; the image attack keeps FIN on every piece, which no stack
    # sends, so for the record-level attack the realistic choice is made.
    pieces = [(d, (fl & ~(PSH | FIN)) if i < len(pay) - 1 else fl, (seq + i) % MOD, pay[i:i + 1]) for i in range(len(pay))]
    return recs[:k] + pieces + recs[k + 1:]


def isn_shift(recs, rng):
    """T_H as far as N can see it: fresh initial sequence numbers in both directions (attack m); every other forged
    field (TTL, ID, ToS, window, options, urgent pointer) is not in the records N reads."""
    off = [int(rng.integers(0, MOD)), int(rng.integers(0, MOD))]
    return [(d, fl, (seq + off[d]) % MOD, pay) for d, fl, seq, pay in recs]


def final_at(recs, proto, icmp=None):
    """Latency of N (W16): the number of packet records after which N's canonical view equals the view of all kept
    records (binary search over prefixes; the prefix view only gains rows / bytes as records arrive). Non-TCP: rows are
    the first 5 datagrams, so min(5, n). Returns (k, rows in the final view)."""
    full = canon(recs, proto, icmp)
    rows = int(full.any(1).sum())
    if proto != 6:
        return min(PACKETS, len(recs)), rows
    lo, hi = 0, len(recs)
    while lo < hi:
        mid = (lo + hi) // 2
        if np.array_equal(canon(recs[:mid], proto, icmp), full):
            hi = mid
        else:
            lo = mid + 1
    return lo, rows


def tcp_usable(recs):
    return len(recs) > 0


def check_invariance(all_recs, protos, seed=0):
    """Flow-by-flow identity of N's input under T_P (add2, split1) and T_H (ISN shift) for TCP flows.
    -> (clean [N,5,320], dict name -> (attacked [N,5,320], applied mask), violation counts)."""
    rng = np.random.default_rng(seed)
    n = len(all_recs)
    clean = np.zeros((n, PACKETS, ROW), np.uint8)
    att = {k: np.zeros((n, PACKETS, ROW), np.uint8) for k in ("add2", "split1", "isn")}
    applied = {k: np.zeros(n, bool) for k in att}
    viol = {k: 0 for k in att}
    for i, (recs, pr) in enumerate(zip(all_recs, protos)):
        icmp = None
        if isinstance(recs, tuple):
            recs, icmp = recs
        clean[i] = canon(recs, pr, icmp)
        for k in att:
            if pr == 6 and tcp_usable(recs):
                r2 = {"add2": lambda r: add2(r), "split1": split1, "isn": lambda r: isn_shift(r, rng)}[k](recs)
                applied[k][i] = r2 != recs
                att[k][i] = canon(r2, pr, icmp)
                viol[k] += int(not np.array_equal(att[k][i], clean[i]))
            else:
                att[k][i] = clean[i]
    return clean, {k: (att[k], applied[k]) for k in att}, viol
