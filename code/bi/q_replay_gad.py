"""Amendment E2b (5GAD-2022 version of q_replay.py): packet-level replay of graded enforcement on raw 5G-NIDD captures (an inline-placement simulation).

The gate sits on the path between the gNB and the core. It cannot judge a flow before its 5th packet (BAG reads five
packets), so the first five packets of every flow pass. From packet 6 on, the policy applies:
  graded : BLOCK drops, RESTRICT is counted separately (rate-limited, not dropped), ALLOW passes
  dropin : every BAG conviction is dropped
  graded+quarantine : additionally, once a source has had a flow BLOCKED, all later packets from that source are dropped
Flows are rebuilt from the pcapng files exactly as the dataset builder did (convert.assemble, inner layout, same flow
keys), then matched to the seed-6 random-split TEST flows; only matched flows are scored (flows capped out of the
dataset or dropped as ambiguous have no label). Verdicts come from the same F, B, C models and certified tau as q_enf.py.
Reported: share of malware packets/bytes dropped, restricted, passed (split into 'first five' and 'allowed later'),
benign packets dropped, flows with fewer than 6 packets (nothing to enforce), and the decision delay.

  python code/bi/q_replay.py --seed 6   -> results/q_replay_nidd_s<seed>.json
"""
import argparse
import collections
import inspect
import json
import sys
import time
from pathlib import Path

import numpy as np

import x_ext as X
from x_ext import E5, R, T, L
import yfa as Y

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "fiveg"))
import convert as C  # noqa: E402

TAUS = [0.999, 0.99, 0.98, 0.95, 0.9, 0.8, 0.7, 0.6, 0.5]
DELTA = 0.01
RUN = "5gad2022"
RAW = Path.home() / "sud/cns/data/raw/5gad"
FILES = ["SYNflood", "SYNScan", "UDPflood", "UDPScan", "TCPConnect", "Slowloris", "Torshammer", "Goldeneye", "SSH"]
PCAP = Path.home() / "sud/cns/data/raw/5gnidd/pcap/BS2"


def patched_assemble():
    src = inspect.getsource(C.assemble).replace("def assemble(", "def assemble_pk(")
    old = '            f["n"] += 1\n'
    assert src.count(old) == 1
    src = src.replace(old, old + '            f.setdefault("pk", []).append((ts, len(ip)))\n')
    exec(src, C.__dict__)
    return C.assemble_pk


def key_of(file, ts, proto, src, sport, dst, dport):
    return (file, round(float(ts), 6), int(proto), str(src), int(sport), str(dst), int(dport))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=6)
    a = ap.parse_args()
    t0 = time.time()
    layout = R.LAYOUT.get(RUN, "ip")
    meta, Xall = R.load(RUN)
    classes = sorted(meta["class"].unique())
    k = len(classes)
    bc = np.isin(classes, list(R.BENIGN))
    y = meta["class"].map({c: i for i, c in enumerate(classes)}).to_numpy()
    tr, te = R.split(meta, "random", a.seed)
    X3 = np.asarray(Xall).reshape(len(Xall), 5, 320)
    Xte, yte = X3[te], y[te]
    yb = bc[yte]
    md = R.OUT / "models"
    F = E5.load_net(md / f"{RUN}_random_mobilenetv2_ce_s{a.seed}.pt", k, layout, False, False)
    B = E5.load_net(md / f"{RUN}_random_mobilenetv2_mask_s{a.seed}.pt", k, layout, True, False)
    import xgboost as xgb
    cm = xgb.XGBClassifier(n_estimators=200, max_depth=6, learning_rate=0.1, tree_method="hist", random_state=a.seed, n_jobs=16)
    cm.fit(E5.c_features(X3[tr], layout), y[tr], sample_weight=L.class_weights(y[tr], k)[y[tr]])

    def soft(z):
        z = z - z.max(1, keepdims=True)
        p = np.exp(z)
        return p / p.sum(1, keepdims=True)

    pF = soft(T.logits_of(F, Xte, 512)); pB = soft(T.logits_of(B, Xte, 512)); pC = cm.predict_proba(E5.c_features(Xte, layout))
    cf, cb, cc = (bc[p.argmax(1)] for p in (pF, pB, pC))
    bag_clear = cf & cb & cc
    s = np.minimum(1 - pB[:, bc].sum(1), 1 - pC[:, bc].sum(1))
    rng = np.random.default_rng(7100 + a.seed)  # same fold construction and certification as q_enf.py
    fold = np.zeros(len(te), int)
    for c in np.unique(yte):
        idx = rng.permutation(np.flatnonzero(yte == c)); fold[idx[1::2]] = 1
    tau = {}
    for f in (0, 1):
        cal = (fold != f) & yb
        t_ok = None
        for t in TAUS:
            if Y.cp_upper(int((s[cal] >= t).sum()), int(cal.sum()), Y.ALPHA) <= DELTA:
                t_ok = t
            else:
                break
        tau[f] = t_ok if t_ok is not None else 1.01
    block = s >= np.array([tau[f] for f in fold])
    level = np.where(block, "block", np.where(bag_clear, "allow", "restrict"))
    mt = meta.iloc[te].reset_index(drop=True)

    def ii(v):
        try:
            return int(v)
        except (TypeError, ValueError):
            return 0

    bycap = collections.defaultdict(dict)
    for i, r in enumerate(mt.itertuples(index=False)):
        key = (ii(r.proto), str(r.src), ii(r.sport), str(r.dst), ii(r.dport))
        bycap[r.capture].setdefault(key, []).append((float(r.ts_first), i))
    lookup = te
    print("test flows", len(te), "tau", tau, flush=True)
    asm = patched_assemble()
    flows = []
    for cap, idx in sorted(bycap.items()):
        kind, name = cap.split("__", 1)
        if kind == "Attacks":
            cands = sorted(RAW.glob(f"Attacks/{name}/allcap_{name}*.pcapng")) or sorted(RAW.glob(f"Attacks/{name}/locap_{name}*.pcapng"))
        else:
            cands = list(RAW.glob(f"{kind}/{name}.pcapng"))
        if not cands:
            print(cap, "no raw capture", flush=True)
            continue
        fl = asm([str(cands[0])], "outer")
        hit = 0
        for f in fl:
            for ts, i in idx.get((f["proto"], f["src"], f["sport"], f["dst"], f["dport"]), []):
                if abs(f["ts_first"] - ts) < 1e-3:
                    f["lvl"], f["conv"], f["benign"], f["cls"] = level[i], ("convict" if not bag_clear[i] else "clear"), bool(yb[i]), str(mt["class"].iat[i])
                    flows.append(f)
                    hit += 1
                    break
        print(cap, "flows", len(fl), "matched", hit, "of", sum(len(v) for v in idx.values()), round(time.time() - t0), "s", flush=True)
    matched = len(flows)

    W = 5  # packets before a decision exists
    # source quarantine time: first moment a flow from the source is BLOCKED (decision at its 5th packet)
    tq = {}
    for f in flows:
        if f["lvl"] == "block" and len(f["pk"]) >= W:
            t = f["pk"][W - 1][0]
            tq[f["src"]] = min(tq.get(f["src"], 1e30), t)

    pols = ("graded", "dropin", "graded_quarantine")
    def blank():
        return {"flows": 0, "pkts": 0, "bytes": 0, "short_flows": 0, "short_pkts": 0,
                **{f"{p}_{o}_{u}": 0 for p in pols for o in ("drop", "restrict", "first5", "allowed") for u in ("pkts", "bytes")},
                "flows_blocked": 0, "flows_blocked_dropin": 0, "delay": [], "delay_pkts": []}
    agg = {"malware": blank(), "benign": blank()}
    per_cls = collections.defaultdict(blank)

    def account(d, f):
        pk = f["pk"]
        n = len(pk)
        d["flows"] += 1
        d["pkts"] += n
        d["bytes"] += sum(b for _, b in pk)
        if n < W + 1:
            d["short_flows"] += 1
            d["short_pkts"] += n
        if n >= W:
            d["delay"].append(pk[W - 1][0] - pk[0][0])
        if f["lvl"] == "block":
            d["flows_blocked"] += 1
        if f["conv"] == "convict":
            d["flows_blocked_dropin"] += 1
        for j, (ts, ln) in enumerate(pk):
            for p in pols:
                if j < W:
                    o = "first5"
                    if p == "graded_quarantine" and ts > tq.get(f["src"], 1e30):
                        o = "drop"
                else:
                    if p == "dropin":
                        o = "drop" if f["conv"] == "convict" else "allowed"
                    else:
                        o = {"block": "drop", "restrict": "restrict", "allow": "allowed"}[f["lvl"]]
                        if p == "graded_quarantine" and o != "drop" and ts > tq.get(f["src"], 1e30):
                            o = "drop"
                d[f"{p}_{o}_pkts"] += 1
                d[f"{p}_{o}_bytes"] += ln

    for f in flows:
        g = "benign" if f["benign"] else "malware"
        account(agg[g], f)
        if not f["benign"]:
            account(per_cls[f["cls"]], f)

    def summarise(d):
        out = {"flows": d["flows"], "packets": d["pkts"], "flows_with_5_or_fewer_packets_pct": 100 * d["short_flows"] / max(d["flows"], 1),
               "packets_in_such_flows_pct": 100 * d["short_pkts"] / max(d["pkts"], 1),
               "flows_blocked_pct": 100 * d["flows_blocked"] / max(d["flows"], 1),
               "flows_blocked_dropin_pct": 100 * d["flows_blocked_dropin"] / max(d["flows"], 1),
               "decision_delay_s_median": float(np.median(d["delay"])) if d["delay"] else None,
               "decision_delay_s_p95": float(np.percentile(d["delay"], 95)) if d["delay"] else None}
        for p in pols:
            for o in ("drop", "restrict", "first5", "allowed"):
                out[f"{p}_{o}_pkt_pct"] = 100 * d[f"{p}_{o}_pkts"] / max(d["pkts"], 1)
                out[f"{p}_{o}_byte_pct"] = 100 * d[f"{p}_{o}_bytes"] / max(d["bytes"], 1)
        return out

    res = {"run": RUN, "seed": a.seed, "tau": [tau[0], tau[1]], "matched_test_flows": matched, "test_flows": len(lookup),
           "malware": summarise(agg["malware"]), "benign": summarise(agg["benign"]),
           "per_malware_class": {c: summarise(d) for c, d in sorted(per_cls.items())},
           "quarantined_sources": len(tq), "seconds": round(time.time() - t0)}
    (R.OUT / "results" / f"q_replay_{RUN}_s{a.seed}.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps({k_: res[k_] for k_ in ("tau", "matched_test_flows", "malware", "benign")}, indent=1, default=float))


if __name__ == "__main__":
    main()
