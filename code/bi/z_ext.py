"""Extension Z1 (PREREG 'Extension Z', 2026-11-23): member N on the canonical view, closing the packet-reshaping case.

One run (nidd | 5gad2022) x seed -> results/z1_<run>_s<seed>.json. Members: F (run.py ce), B (run.py mask), C (XGBoost
on length features, as x_ext), N (run.py ce --view canon). On 5gad2022 only flows with a canonical view are scored.
Pipelines (each member clears when its top class is benign):
  BAG  = F & B & C        BAG+N = F & B & C & N        FBN = F & B & N
  * clean metrics
  * T_P: add2 / split1 on malware test flows (images: attacks.py; canonical view: canon.py record-level attacks).
    Bound of a pipeline that contains N: N's clean clear rate on the same flows (N's input cannot change).
  * T_H: header attacks a/b/m on images; N's input under T_H is the ISN-shifted canonical view.
    Bound: clear rate of the pipeline's blind part (B&C, B&C&N, B&N) on the reached flows.
  * check: canonical inputs identical under every attack (count of changed flows)
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score

import x_ext as X
from x_ext import E5, R, T, L


SCAN_W, SCAN_FP = 60.0, 0.005  # Amendment Z5 constants (fixed before any run)


def scan_counts(meta, dg):
    """Per flow: number of distinct (dst, dport) targets among the degenerate flows of the same source whose first
    packet lies in (ts - SCAN_W, ts]. Uses no labels; addresses / ports are outside M and outside T_P."""
    ts = meta["ts_first"].astype(float).to_numpy()
    src = meta["src"].astype(str).to_numpy()
    tgt = (meta["dst"].astype(str) + ":" + meta["dport"].astype(str)).to_numpy()
    out = np.zeros(len(meta), int)
    import collections
    for s_ in np.unique(src[dg]):
        idx = np.flatnonzero(dg & (src == s_))
        idx = idx[np.argsort(ts[idx], kind="stable")]
        win, cnt, j = collections.deque(), collections.Counter(), 0
        for i in idx:
            win.append(i)
            cnt[tgt[i]] += 1
            while ts[win[0]] <= ts[i] - SCAN_W:
                o = win.popleft()
                cnt[tgt[o]] -= 1
                if not cnt[tgt[o]]:
                    del cnt[tgt[o]]
            out[i] = len(cnt)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, choices=["nidd", "5gad2022"])
    ap.add_argument("--seed", type=int, default=6)
    ap.add_argument("--degen", action="store_true",
                    help="exploratory (after Z1 scoring): add FBN_D / BAG+N_D where flows whose canonical view is degenerate "
                         "(<= 1 row, no payload; T_P-invariant) are exempt from N; writes z1d_<run>_s<seed>.json")
    ap.add_argument("--scan", action="store_true",
                    help="Amendment Z5: also FBN_DS / BAG+N_DS: a degenerate flow is exempt from N only if its source is "
                         "not flagged as a scanner (distinct (dst, dport) targets of its degenerate flows in the last "
                         "SCAN_W seconds >= k, k fixed on training flows); writes z5_<run>_s<seed>.json")
    ap.add_argument("--dump", action="store_true",
                    help="Amendment Q: also save per-flow member decisions (results/zdump_<run>_s<seed>.npz) for the "
                         "ablations; the JSON goes to z5_<run>_s<seed>_dumpcheck.json (registered files untouched)")
    a = ap.parse_args()
    if a.dump:
        a.scan = True
    if a.scan:
        a.degen = True
    t0 = time.time()
    layout = R.LAYOUT.get(a.run, "ip")
    meta, Xall = R.load(a.run)
    classes = sorted(meta["class"].unique())
    k = len(classes)
    bc = np.isin(classes, list(R.BENIGN))
    first_benign = int(np.flatnonzero(bc)[0])
    y = meta["class"].map({c: i for i, c in enumerate(classes)}).to_numpy()
    tr, te_all = R.split(meta, "random", a.seed)
    X3 = np.asarray(Xall).reshape(len(Xall), 5, 320)
    cz = np.load(Path(L.DATA) / f"{a.run}_canon.npz")
    avail = cz["avail"] if "avail" in cz else np.ones(len(meta), bool)
    te = te_all[avail[te_all]]
    Xte, yte = X3[te], y[te]
    yb = bc[yte]
    CN = {kk: cz[kk].reshape(len(meta), 5, 320) for kk in ("clean", "add2", "split1", "isn")}
    _c = CN["clean"][te]
    DG = (_c.any(2).sum(1) <= 1) & ~_c[:, :, 80:].any((1, 2))  # degenerate canonical view (invariant: checked)
    if a.scan:
        _a = CN["clean"]
        dg_all = (_a.any(2).sum(1) <= 1) & ~_a[:, :, 80:].any((1, 2)) & avail
        cnt = scan_counts(meta, dg_all)
        # k: smallest count threshold flagging <= SCAN_FP of benign TRAINING flows (labels used only on training flows)
        btr = tr[bc[y[tr]]]
        ks = np.arange(1, int(cnt.max()) + 2)
        kk_ = next(int(k_) for k_ in ks if np.mean(dg_all[btr] & (cnt[btr] >= k_)) <= SCAN_FP)
        SC_all = dg_all & (cnt >= kk_)
        SC = SC_all[te]
    mdir = R.OUT / "models"
    fF, fB = mdir / f"{a.run}_random_mobilenetv2_ce_s{a.seed}.pt", mdir / f"{a.run}_random_mobilenetv2_mask_s{a.seed}.pt"
    fN = mdir / f"{a.run}_random_mobilenetv2_ce_canon_s{a.seed}.pt"
    for f in (fF, fB, fN):
        if not f.exists():
            raise SystemExit(f"missing member weights {f}")
    F = E5.load_net(fF, k, layout, False, False)
    B = E5.load_net(fB, k, layout, True, False)
    N = E5.load_net(fN, k, layout, False, False)
    import xgboost as xgb
    cm = xgb.XGBClassifier(n_estimators=200, max_depth=6, learning_rate=0.1, tree_method="hist", random_state=a.seed,
                           n_jobs=16)
    cm.fit(E5.c_features(X3[tr], layout), y[tr], sample_weight=L.class_weights(y[tr], k)[y[tr]])

    def logits(Zimg, Zcan):
        return {"F": T.logits_of(F, Zimg, 2048), "B": T.logits_of(B, Zimg, 2048),
                "C": np.log(np.maximum(cm.predict_proba(E5.c_features(Zimg, layout)), 1e-9)),
                "N": T.logits_of(N, Zcan, 2048)}
    PIPES = {"BAG": "FBC", "BAG+N": "FBCN", "FBN": "FBN"}
    BLIND = {"BAG": "BC", "BAG+N": "BCN", "FBN": "BN"}
    if a.degen:
        PIPES.update({"BAG+N_D": "FBCD", "FBN_D": "FBD"})
        BLIND.update({"BAG+N_D": "BCD", "FBN_D": "BD"})
    if a.scan:
        PIPES.update({"BAG+N_DS": "FBCS", "FBN_DS": "FBS"})
        BLIND.update({"BAG+N_DS": "BCS", "FBN_DS": "BS"})

    def decisions(Z, sel=None):
        clr = {m: bc[z.argmax(1)] for m, z in Z.items()}
        top = {m: np.where(bc, -np.inf, z).argmax(1) for m, z in Z.items()}
        if a.degen:
            dg = DG if sel is None else DG[sel]
            clr["D"] = clr["N"] | dg
            top["D"] = top["N"]
        if a.scan:
            sc = SC if sel is None else SC[sel]
            clr["S"] = clr["N"] | (dg & ~sc)
            top["S"] = top["N"]
        out = {}
        for p, mem in PIPES.items():
            cl = np.logical_and.reduce([clr[m] for m in mem])
            lab = np.full(len(cl), first_benign)
            for m in reversed(mem):  # first convicting member (in F, B, C, N order) names the class
                lab = np.where(~clr[m], top[m], lab)
            out[p] = (cl, lab, np.logical_and.reduce([clr[m] for m in BLIND[p]]))
        for m in clr:
            if m not in ("D", "S"):
                out[m] = (clr[m], np.where(clr[m], first_benign, top[m]), clr[m])
        return out

    Z0 = logits(Xte, CN["clean"][te])
    D0 = decisions(Z0)
    MEM = "FBCN"
    dump = {}
    if a.dump:
        dump["te"], dump["yte"], dump["yb"], dump["DG"], dump["SC"] = te, yte, yb, DG, SC
        dump["clean_clr"] = np.stack([D0[m][0] for m in MEM], 1)
        dump["clean_top"] = np.stack([np.where(bc, -np.inf, Z0[m]).argmax(1) for m in MEM], 1)
        dump["k_scan"] = kk_
    res = {"run": a.run, "seed": a.seed, "n_test": int(len(te)), "n_test_all": int(len(te_all)),
           "coverage_test_pct": 100 * len(te) / len(te_all), "weights": [str(fF), str(fB), str(fN)]}
    for p, (cl, lab, _) in D0.items():
        res[p] = {"benign_recall": 100 * float(cl[yb].mean()), "attack_recall": 100 * float((~cl[~yb]).mean()),
                  "macro_f1": 100 * f1_score(yte, lab, average="macro"),
                  "binary_macro_f1": 100 * f1_score(yb, cl, average="macro")}
    inv = {}
    # ---- T_P
    mal = ~yb
    for pk, fn in (("add2", lambda Z: R.A.add_packets(Z, 2, only=mal)), ("split1", lambda Z: R.A.resegment(Z, 1, only=mal))):
        Zi = fn(Xte)
        ch = (Zi != Xte).any((1, 2)) & mal
        Zc = np.where(ch[:, None, None], CN[pk][te], CN["clean"][te])
        inv[pk] = int((Zc != CN["clean"][te]).any((1, 2)).sum())
        D = decisions(logits(Zi, Zc))
        if a.dump:
            dump[f"{pk}_ch"] = ch
            dump[f"{pk}_clr"] = np.stack([D[m][0] for m in MEM], 1)
        r = {"n": int(ch.sum())}
        for p, (cl, _, _) in D.items():
            r[p] = 100 * float(cl[ch].mean()) if ch.any() else float("nan")
            if p in PIPES and "S" in PIPES[p]:
                r[p + "_bound"] = 100 * float((D0["N"][0] | (DG & ~SC))[ch].mean()) if ch.any() else float("nan")
                pr = ch & DG
                r[p + "_probes"] = 100 * float(cl[pr].mean()) if pr.any() else float("nan")
                r["BAG_probes"] = 100 * float(D["BAG"][0][pr].mean()) if pr.any() else float("nan")
                r["FBN_D_probes"] = 100 * float(D["FBN_D"][0][pr].mean()) if pr.any() else float("nan")
                r["n_probes"] = int(pr.sum())
                r[p + "_exceeded"] = bool(r[p] > r[p + "_bound"] + 1e-9)
            elif "D" in PIPES.get(p, p):
                r[p + "_bound"] = 100 * float((D0["N"][0] | DG)[ch].mean()) if ch.any() else float("nan")
                nd = ch & ~DG
                r[p + "_nondegenerate"] = 100 * float(cl[nd].mean()) if nd.any() else float("nan")
                r[p + "_nondegenerate_bound"] = 100 * float(D0["N"][0][nd].mean()) if nd.any() else float("nan")
                r["BAG_nondegenerate"] = 100 * float(D["BAG"][0][nd].mean()) if nd.any() else float("nan")
                r["n_nondegenerate"] = int(nd.sum())
                r[p + "_exceeded"] = bool(r[p] > r[p + "_bound"] + 1e-9)
            elif "N" in PIPES.get(p, p):
                r[p + "_bound"] = 100 * float(D0["N"][0][ch].mean()) if ch.any() else float("nan")
                r[p + "_exceeded"] = bool(r[p] > r[p + "_bound"] + 1e-9)
        res[f"packet_{pk}"] = r
    # ---- T_H
    suite = R.attack_suite(Xte, yb, layout, a.seed)
    for atk, (forged, idx) in suite.items():
        orig = Xte[idx]
        cl = {p: np.zeros(len(idx), bool) for p in PIPES}
        blind = {p: np.zeros(len(idx), bool) for p in PIPES}
        reached = np.zeros(len(idx), bool)
        viol = 0
        Zc = CN["isn"][te][idx]
        inv[f"header_{atk}"] = int((Zc != CN["clean"][te][idx]).any((1, 2)).sum())
        for d in range(len(forged)):
            Zf = forged[d]
            chh = (Zf != orig).any((1, 2))
            reached |= chh
            viol += int((~(R.zero_m_np(Zf, layout) == R.zero_m_np(orig, layout)).all((1, 2))).sum())
            D = decisions(logits(Zf, Zc), idx)
            if a.dump:
                dump.setdefault(f"h_{atk}_ch", []).append(chh)
                dump.setdefault(f"h_{atk}_clr", []).append(np.stack([D[m][0] for m in MEM], 1))
                dump[f"h_{atk}_idx"] = idx
            for p in PIPES:
                cl[p] |= D[p][0] & chh
                blind[p] |= D[p][2] & chh
        r = {"n_reached": int(reached.sum()), "blind_input_violations": viol}
        for p in PIPES:
            r[p] = 100 * float(cl[p][reached].mean()) if reached.any() else float("nan")
            r[p + "_bound"] = 100 * float(blind[p][reached].mean()) if reached.any() else float("nan")
            r[p + "_exceeded"] = bool(r[p] > r[p + "_bound"] + 1e-9)
        res[f"header_{atk}"] = r
    res["canon_input_changed"] = inv
    res["seconds"] = round(time.time() - t0)
    if a.scan:
        res["scan"] = {"window_s": SCAN_W, "k": kk_, "fp_target": SCAN_FP,
                       "flagged_benign_test_pct": 100 * float(SC[yb].mean()),
                       "flagged_degenerate_malware_test_pct": 100 * float(SC[~yb & DG].mean()) if (~yb & DG).any() else None,
                       "flagged_benign_train_pct": 100 * float(SC_all[btr].mean())}
    res["degenerate_benign_pct"] = 100 * float(DG[yb].mean())
    res["degenerate_malware_pct"] = 100 * float(DG[~yb].mean())
    if a.dump:
        for kk in list(dump):
            if isinstance(dump[kk], list):
                dump[kk] = np.stack(dump[kk])
        m_ = meta
        dump["all_ts"] = m_["ts_first"].astype(float).to_numpy()
        dump["all_src"] = m_["src"].astype(str).factorize()[0]
        dump["all_tgt"] = (m_["dst"].astype(str) + ":" + m_["dport"].astype(str)).factorize()[0]
        dump["all_dst"] = m_["dst"].astype(str).factorize()[0]
        dump["all_dg"] = dg_all
        dump["all_avail"] = avail
        dump["all_yb"] = bc[y]
        trm = np.zeros(len(meta), bool)
        trm[tr] = True
        dump["all_train"] = trm
        np.savez_compressed(R.OUT / "results" / f"zdump_{a.run}_s{a.seed}.npz", **dump)
    (R.OUT / "results" / (f"z5_{a.run}_s{a.seed}_dumpcheck.json" if a.dump else f"z5_{a.run}_s{a.seed}.json" if a.scan else f"z1{'d' if a.degen else ''}_{a.run}_s{a.seed}.json")).write_text(json.dumps(res, indent=1, default=float))
    for p in list(PIPES) + ["F", "B", "C", "N"]:
        print(f"  {p:6s} benRec {res[p]['benign_recall']:6.2f} attRec {res[p]['attack_recall']:6.2f} F1 {res[p]['macro_f1']:6.2f}"
              f"  add2 {res['packet_add2'][p]:5.2f} split1 {res['packet_split1'][p]:5.2f}"
              + "".join(f"  {atk}:{res['header_' + atk][p]:.2f}" for atk in suite if p in PIPES))
    print("  canon input changed", inv, f"{res['seconds']}s", flush=True)


if __name__ == "__main__":
    main()
