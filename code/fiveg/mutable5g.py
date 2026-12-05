"""The 3GPP mutable set M (mutable_5g.yaml) on images and on raw packets: masks, forging attacks, verification.

Image functions work on uint8 arrays [N, 5, 320] (or [N, 40, 40]) of the given layout:
  m_bits(X, layout)          uint8 array of the same shape: the bits of M in each byte (0 = byte not in M)
  zero_m(X, layout)          X with every bit of M cleared  (what the header-blind model B sees)
  forge_random(X, layout, rng, only=None)   (b)-style attack: random valid values in M, per flow
  forge_donor(X, donors, layout, rng, only=None)  (a)-style attack: M bits copied from a benign donor flow
Layouts: 'pfcp' (TS 29.244 header from row byte 0), 'gtpu_outer' (outer IPv4/UDP in bytes 0-79, GTP-U from 80).
For layouts 'outer'/'inner' with IP/TCP rows, use the earlier code (kaggle/litcvit/light.py fields, attacks.py).

Raw-packet functions (verification harness): rewrite_pfcp_packet(ip_bytes, ...) returns a forged IP packet with the
UDP checksum recomputed; verify.py re-parses with scapy.
"""
import numpy as np

PACKETS, ROW = 5, 320
REQUEST_TYPES = {1, 3, 5, 7, 9, 50, 52, 54, 56}  # TS 29.244 Table 7.3-1: heartbeat, PFD mgmt, assoc setup/update/release, node report, session est/mod/del/report


def _rows(X):
    X = np.asarray(X)
    return X.reshape(len(X), PACKETS, ROW)


# ---------------------------------------------------------------- PFCP layout

def pfcp_present(X):
    X = _rows(X)
    return (X[..., 0] >> 5 == 1) & (X[..., 2:4].astype(int).sum(-1) > 0)  # version 1 and non-zero length


def pfcp_m_bits(X):
    X = _rows(X)
    bits = np.zeros_like(X)
    p = pfcp_present(X)
    s = (X[..., 0] & 1).astype(bool) & p
    n = ~(X[..., 0] & 1).astype(bool) & p
    bits[..., 0] = np.where(s, 0x02, 0)           # MP flag (session messages only)
    bits[..., 15] = np.where(s, 0xF0, 0)          # Message Priority nibble
    for o in (12, 13, 14):
        bits[..., o] = np.where(s, 0xFF, bits[..., o])  # sequence number, S=1
    for o in (4, 5, 6):
        bits[..., o] = np.where(n, 0xFF, bits[..., o])  # sequence number, S=0
    return bits


def _seq_pos(X):
    """[N, 5] offset of the 3-byte sequence number (-1 if no message)."""
    X = _rows(X)
    p = pfcp_present(X)
    return np.where(p, np.where(X[..., 0] & 1, 12, 4), -1)


def _get_seq(X, pos):
    X = _rows(X)
    out = np.zeros(pos.shape, np.int64)
    for k in range(3):
        idx = np.clip(pos + k, 0, ROW - 1)[..., None]
        out = out << 8 | np.take_along_axis(X, idx, -1)[..., 0].astype(np.int64)
    return np.where(pos >= 0, out, -1)


def _set_seq(X, pos, val):
    for k in range(3):
        b = (val >> (8 * (2 - k))) & 0xFF
        i, j = np.nonzero(pos >= 0)
        X[i, j, pos[i, j] + k] = b[i, j]


def pfcp_forge_random(X, rng, only=None):
    """Random valid M values per flow: one sequence shift d per window (bijective, keeps request/response matching
    and uniqueness), random MP flag and priority per session message."""
    X = _rows(X).copy()
    sel = np.ones(len(X), bool) if only is None else np.asarray(only, bool)
    pos = _seq_pos(X)
    seq = _get_seq(X, pos)
    d = rng.integers(1, 2 ** 24, len(X))[:, None]
    new = np.where(seq >= 0, (seq + d) % (2 ** 24), -1)
    new = np.where(sel[:, None], new, seq)
    _set_seq(X, np.where(sel[:, None], pos, -1), new)
    s = (X[..., 0] & 1).astype(bool) & pfcp_present(X) & sel[:, None]
    mp = rng.integers(0, 2, s.shape).astype(bool)
    pr = rng.integers(0, 16, s.shape)
    X[..., 0] = np.where(s, (X[..., 0] & ~np.uint8(0x02)) | np.where(mp, 0x02, 0).astype(np.uint8), X[..., 0])
    X[..., 15] = np.where(s, (X[..., 15] & 0x0F) | np.where(mp, pr << 4, 0).astype(np.uint8), X[..., 15])
    return X


def pfcp_forge_donor(X, donors, rng, only=None):
    """Copy M from a benign donor window with the same sequence of message types (and S flags): the donor's
    sequence numbers (shifted so the window's first number matches the donor's) and MP/priority."""
    X = _rows(X).copy()
    D = _rows(donors)
    sel = np.ones(len(X), bool) if only is None else np.asarray(only, bool)
    key = lambda A: [tuple(r) for r in np.where(pfcp_present(A), A[..., 1].astype(int) * 2 + (A[..., 0] & 1), -1)]
    dk = {}
    for i, k in enumerate(key(D)):
        dk.setdefault(k, []).append(i)
    has = np.zeros(len(X), bool)
    xk = key(X)
    for i in np.flatnonzero(sel):
        cands = dk.get(xk[i])
        if not cands:
            continue
        j = cands[rng.integers(len(cands))]
        bits = pfcp_m_bits(X[i:i + 1])[0]
        orig = X[i:i + 1].copy()
        X[i] = (X[i] & ~bits) | (D[j] & bits)
        # keep request/response matching (TS 29.244 6.4): a response that echoed a request's number before the attack
        # echoes the request's new number after it
        pos = _seq_pos(orig)
        s0, s1 = _get_seq(orig, pos)[0], _get_seq(X[i:i + 1], pos)
        types = orig[0, :, 1].astype(int)
        for a in range(PACKETS):
            for b in range(a + 1, PACKETS):
                if pos[0, a] >= 0 and pos[0, b] >= 0 and types[a] in REQUEST_TYPES and types[b] == types[a] + 1 and s0[a] == s0[b]:
                    s1[0, b] = s1[0, a]
        _set_seq(X[i:i + 1], pos, s1)
        has[i] = True
    return X, has


# ---------------------------------------------------------------- GTP-U outer layout (T-gNB)

def gtpu_outer_m_bits(X):
    """Outer IPv4 ID (4-5), TTL (8), header checksum (10-11), UDP checksum (ihl+6..7), and the GTP-U sequence number
    (payload bytes 8-9 of the GTP header) when S=1. Rows that are not IPv4/UDP/GTP-U get no bits."""
    X = _rows(X)
    bits = np.zeros_like(X)
    v4 = X[..., 0] >> 4 == 4
    ihl = (X[..., 0].astype(int) & 15) * 4
    udp = v4 & (X[..., 9] == 17)
    gtp = udp & (X[..., 80] >> 5 == 1) & (X[..., 81] == 0xFF)
    for o in (4, 5, 8, 10, 11):
        bits[..., o] = np.where(gtp, 0xFF, 0)
    i, j = np.nonzero(gtp)
    for k in (6, 7):
        bits[i, j, ihl[i, j] + k] = 0xFF
    seq_on = gtp & (X[..., 80] & 0x02).astype(bool)
    bits[..., 88] = np.where(seq_on, 0xFF, 0)
    bits[..., 89] = np.where(seq_on, 0xFF, 0)
    return bits


# ---------------------------------------------------------------- generic

M_BITS = {"pfcp": pfcp_m_bits, "gtpu_outer": gtpu_outer_m_bits}


def m_bits(X, layout):
    return M_BITS[layout](X)


def zero_m(X, layout):
    X = _rows(X)
    return X & ~m_bits(X, layout)


# ---------------------------------------------------------------- raw packets (verification)

def ones_complement_sum(data):
    if len(data) % 2:
        data += b"\0"
    s = sum(int.from_bytes(data[i:i + 2], "big") for i in range(0, len(data), 2))
    while s >> 16:
        s = (s & 0xFFFF) + (s >> 16)
    return s


def udp_checksum_v4(ip, l4, total):
    src, dst = ip[12:16], ip[16:20]
    udp = bytearray(ip[l4:total])
    udp[6:8] = b"\0\0"
    pseudo = src + dst + b"\0\x11" + len(udp).to_bytes(2, "big")
    c = 0xFFFF - ones_complement_sum(bytes(pseudo + udp))
    return c or 0xFFFF


def rewrite_pfcp_packet(ip, l4, total, new_msg):
    """Replace the PFCP message (UDP payload) of IPv4 packet `ip` with `new_msg` (same length) and fix the UDP checksum."""
    out = bytearray(ip)
    assert len(new_msg) == total - l4 - 8
    out[l4 + 8:total] = new_msg
    if out[l4 + 6:l4 + 8] != b"\0\0":  # checksum in use -> recompute
        out[l4 + 6:l4 + 8] = udp_checksum_v4(bytes(out), l4, total).to_bytes(2, "big")
    return bytes(out)
