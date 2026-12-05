"""Amendment Q (PREREG, 2026-11-24): ablations from per-flow dumps (z_ext --dump), CPU only.

  Q3  component ablation: every member combination of F, B, C, N (+ degenerate exemption D, + scan counter S):
      clean benign / attack recall, packet attacks add2 / split1, header attacks a / b / m, and which guarantee holds.
  Q4  scan detector ablation: window counter over W x fp-target grid; CUSUM threshold-random-walk (TRW, Jung et al.
      2004) on first-contact outcomes (failure = degenerate canonical view), no time window; slow-scan simulation
      (malware flow times dilated x s per source).
  Q5  decision latency split by outcome: a flow F or B convicts is decided at the F/B window; only flows F and B clear
      wait for N's final canonical view.

  python code/bi/q_ablate.py --run nidd --seeds 9 10 11 12 13 14
"""
import argparse
import collections
import itertools
import json
from pathlib import Path

import numpy as np

import run as R

PIPES = {"F": "F", "B": "B", "C": "C", "N": "N", "F&B": "FB", "F&C": "FC", "B&C": "BC", "BAG": "FBC", "F&N": "FN",
         "B&N": "BN", "FBN": "FBN", "BAG+N": "FBCN", "FBN_D": "FBD", "FBN_DS": "FBS", "BAG+N_DS": "FBCS",
         "B&S": "BS", "FBN_DT": "FBT"}
WINDOWS = [10.0, 30.0, 60.0, 300.0, 900.0, 3600.0]
FPS = [0.001, 0.005, 0.01, 0.02]
DILATE = [1, 10, 100, 1000]


def window_counts(ts, src, tgt, dg, W):
    out = np.zeros(len(ts), int)
    for s_ in np.unique(src[dg]):
        idx = np.flatnonzero(dg & (src == s_))
        idx = idx[np.argsort(ts[idx], kind="stable")]
        win, cnt = collections.deque(), collections.Counter()
        for i in idx:
            win.append(i)
            cnt[tgt[i]] += 1
            while ts[win[0]] <= ts[i] - W:
                o = win.popleft()
                cnt[tgt[o]] -= 1
                if not cnt[tgt[o]]:
                    del cnt[tgt[o]]
            out[i] = len(cnt)
    return out


def k_for(score, dg, btr, fp):
    ks = np.unique(np.concatenate([[np.inf], score[dg]]))
    ok = [k for k in ks if np.mean(dg[btr] & (score[btr] >= k)) <= fp]
    return float(min(ok))


def trw_scores(ts, src, tgt, dg, avail, th0, th1):
    """CUSUM of the TRW log-likelihood ratio per source over first contacts (failure = degenerate); time-free."""
    up, dn = np.log(th1 / th0), np.log((1 - th1) / (1 - th0))
    out = np.zeros(len(ts))
    for s_ in np.unique(src[avail]):
        idx = np.flatnonzero(avail & (src == s_))
        idx = idx[np.argsort(ts[idx], kind="stable")]
        seen, lam = set(), 0.0
        for i in idx:
            if tgt[i] not in seen:
                seen.add(tgt[i])
                lam = max(0.0, lam + (up if dg[i] else dn))
            out[i] = lam
    return out


def acq(clr, ch):
    return 100 * float(clr[ch].mean()) if ch.any() else float("nan")


def one(run, seed, lat):
    z = np.load(R.OUT / "results" / f"zdump_{run}_s{seed}.npz")
    te, yb, DG, SC = z["te"], z["yb"], z["DG"], z["SC"]
    ts, src, tgt, dg, avail = z["all_ts"], z["all_src"], z["all_tgt"], z["all_dg"], z["all_avail"]
    ybA, trm = z["all_yb"], z["all_train"]
    btr = np.flatnonzero(trm & ybA & avail)
    res = {"run": run, "seed": seed}

    def mem(clr, sc, ST=None):
        d = {m: clr[:, i] for i, m in enumerate("FBCN")}
        d["D"] = d["N"] | DG
        d["S"] = d["N"] | (DG & ~sc)
        if ST is not None:
            d["T"] = d["N"] | (DG & ~ST)
        return d

    def pipes(d, which=PIPES):
        return {p: np.logical_and.reduce([d[m] for m in mem_]) for p, mem_ in which.items() if all(m in d for m in mem_)}

    # ---- TRW (Q4): theta from TRAINING first contacts only
    fc = np.zeros(len(ts), bool)
    for s_ in np.unique(src[avail]):
        idx = np.flatnonzero(avail & (src == s_))
        idx = idx[np.argsort(ts[idx], kind="stable")]
        _, first = np.unique(tgt[idx], return_index=True)
        fc[idx[first]] = True
    th0 = float(np.clip(dg[fc & trm & ybA].mean(), 0.01, 0.99))
    th1 = float(np.clip(dg[fc & trm & ~ybA & avail].mean(), 0.01, 0.99))
    if th1 <= th0:
        th1 = min(0.99, th0 + 0.5 * (1 - th0))
    trw = trw_scores(ts, src, tgt, dg, avail, th0, th1)
    eta = k_for(trw, dg, btr, 0.005)
    ST_all = dg & (trw >= eta)
    ST = ST_all[te]
    res["trw"] = {"theta0": th0, "theta1": th1, "log_eta": eta, "flagged_benign_test_pct": 100 * float(ST[yb].mean()),
                  "flagged_probe_test_pct": 100 * float(ST[~yb & DG].mean()) if (~yb & DG).any() else None}
    # ---- Q3 component ablation
    d0 = mem(z["clean_clr"], SC, ST)
    c0 = pipes(d0)
    tab = {}
    for p, cl in c0.items():
        r = {"benign_recall": 100 * float(cl[yb].mean()), "attack_recall": 100 * float((~cl[~yb]).mean())}
        for pk in ("add2", "split1"):
            ch = z[f"{pk}_ch"]
            r[pk] = acq(pipes(mem(z[f"{pk}_clr"], SC, ST))[p], ch)
            r[pk + "_probes"] = acq(pipes(mem(z[f"{pk}_clr"], SC, ST))[p], ch & DG)
        for atk in ("a", "b", "m"):
            if f"h_{atk}_clr" not in z:
                continue
            chs, clrs, idx = z[f"h_{atk}_ch"], z[f"h_{atk}_clr"], z[f"h_{atk}_idx"]
            got = np.zeros(len(idx), bool)
            reached = chs.any(0)
            for dd in range(len(chs)):
                dm = {m: clrs[dd][:, i] for i, m in enumerate("FBCN")}
                dm["D"] = dm["N"] | DG[idx]
                dm["S"] = dm["N"] | (DG[idx] & ~SC[idx])
                dm["T"] = dm["N"] | (DG[idx] & ~ST[idx])
                got |= np.logical_and.reduce([dm[m] for m in PIPES[p]]) & chs[dd]
            r[f"header_{atk}"] = 100 * float(got[reached].mean()) if reached.any() else float("nan")
        mm = PIPES[p]
        r["TH_bound"] = any(m in mm for m in "BCNDST")
        r["TP_bound"] = "N" in mm or "S" in mm or "T" in mm
        r["TP_bound_nonprobe_only"] = "D" in mm and not r["TP_bound"]
        tab[p] = r
    res["ablation"] = tab
    # ---- Q4 window-counter grid (+ TRW) and slow-scan simulation
    grid = {}
    for W in WINDOWS:
        cnt = window_counts(ts, src, tgt, dg, W)
        for fp in FPS:
            k = k_for(cnt.astype(float), dg, btr, fp)
            sc = (dg & (cnt >= k))[te]
            d = mem(z["clean_clr"], sc)
            cl = np.logical_and.reduce([d[m] for m in "FBS"])
            da = mem(z["add2_clr"], sc)
            ca = np.logical_and.reduce([da[m] for m in "FBS"])
            ch = z["add2_ch"]
            grid[f"W{int(W)}_fp{fp}"] = {"W": W, "fp": fp, "k": k, "evade_below_targets_per_min": 60.0 * k / W,
                                         "flagged_benign_test_pct": 100 * float(sc[yb].mean()),
                                         "FBN_DS_benign_recall": 100 * float(cl[yb].mean()),
                                         "add2_all": acq(ca, ch), "add2_probes": acq(ca, ch & DG)}
    res["window_grid"] = grid
    slow = {}
    cnt60 = window_counts(ts, src, tgt, dg, 60.0)
    k60 = k_for(cnt60.astype(float), dg, btr, 0.005)
    mal = ~ybA & avail
    for s in DILATE:
        ts2 = ts.copy()
        for s_ in np.unique(src[mal]):
            ii = np.flatnonzero(mal & (src == s_))
            t0 = ts[ii].min()
            ts2[ii] = t0 + s * (ts[ii] - t0)
        c2 = window_counts(ts2, src, tgt, dg, 60.0)
        sc_w = (dg & (c2 >= k60))[te]
        sc_t = (dg & (trw_scores(ts2, src, tgt, dg, avail, th0, th1) >= eta))[te]
        row = {}
        for nm, sc in (("window60", sc_w), ("trw", sc_t), ("either", sc_w | sc_t)):
            da = mem(z["add2_clr"], sc)
            ca = np.logical_and.reduce([da[m] for m in "FBS"])
            row[nm] = {"probes_flagged_pct": 100 * float(sc[~yb & DG].mean()) if (~yb & DG).any() else None,
                       "add2_probes_acquitted": acq(ca, z["add2_ch"] & DG),
                       "benign_flagged_pct": 100 * float(sc[yb].mean())}
        slow[f"x{s}"] = row
    res["slow_scan"] = slow
    # ---- Q5 latency by outcome
    if lat is not None:
        nfin, tot = lat
        fwin = np.minimum(5, tot[te])
        nf = np.maximum(fwin, nfin[te])
        cf, cb = d0["F"], d0["B"]
        conv_fb = ~(cf & cb)
        tdec = np.where(conv_fb, fwin, nf)
        out = {}
        for nm, msk in (("malware", ~yb), ("benign", yb)):
            out[nm] = {"n": int(msk.sum()), "decided_at_FB_window_pct": 100 * float((tdec[msk] <= fwin[msk]).mean()),
                       "FBN_DS_median": float(np.median(tdec[msk])), "FBN_DS_p90": float(np.percentile(tdec[msk], 90)),
                       "FBN_DS_p99": float(np.percentile(tdec[msk], 99)), "BAG_median": float(np.median(fwin[msk])),
                       "BAG_p99": float(np.percentile(fwin[msk], 99)),
                       "extra_packets_mean": float((tdec[msk] - fwin[msk]).mean())}
        res["latency"] = out
    return res


def load_lat(run, n_all, avail):
    cands = {"nidd": [R.OUT / "data" / "flows5g_niddl" / "nidd_latency.npz"],
             "5gad2022": [R.OUT / "scratch" / "lat" / "5gad2022_canon_latency.npz"]}[run]
    for f in cands:
        if f.exists():
            z = np.load(f)
            nk = "n_final" if "n_final" in z else [k for k in z.files if "final" in k][0]
            tk = "total_packets" if "total_packets" in z else None
            nfin, tot = z[nk].astype(float), (z[tk].astype(float) if tk else None)
            if len(nfin) != n_all:  # stored for available flows only
                a_ = np.full(n_all, np.nan)
                a_[avail] = nfin
                nfin = a_
                if tot is not None:
                    b_ = np.full(n_all, np.nan)
                    b_[avail] = tot
                    tot = b_
            if tot is None:
                meta, _ = R.load(run)
                tot = meta["packets"].astype(float).to_numpy()
            return nfin, tot
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", required=True)
    a = ap.parse_args()
    out = []
    for s in a.seeds:
        z = np.load(R.OUT / "results" / f"zdump_{a.run}_s{s}.npz")
        lat = load_lat(a.run, len(z["all_ts"]), z["all_avail"])
        r = one(a.run, s, lat)
        out.append(r)
        ab = r["ablation"]
        print(f"{a.run} s{s} trw {r['trw']}")
        for p, v in ab.items():
            print(f"  {p:9s} ben {v['benign_recall']:6.2f} att {v['attack_recall']:6.2f} add2 {v['add2']:6.2f} "
                  f"split1 {v['split1']:6.2f} hdr {v.get('header_a', float('nan')):5.2f}/{v.get('header_b', float('nan')):5.2f}"
                  f"/{v.get('header_m', float('nan')):5.2f} TH {v['TH_bound']} TP {v['TP_bound']}", flush=True)
    (R.OUT / "results" / f"q_ablate_{a.run}.json").write_text(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()
