"""Extension X (PREREG 'Extension X', registered 2026-11-22): forgery-aware composition.

One run x seed x member family -> results/x_<run>_s<seed>_<members>.json with, on identical test flows:
  BAG, tiered (E5-1), tiered_FL (F names blind-convicted flows), tiered_FL_strict (tier-0 TARGET 0.001),
  tiered_CO (tier 0 may only convict, TARGET 0.001; F names convicted flows), and the members F, B, C.
  * clean metrics; tier-0 vs B accuracy on resolved flows (loose and strict thresholds)
  * header attacks a/b(/m) (threat model T_H) with each pipeline's blind-pipeline bound
  * packet attacks add2 / split1 (threat model T_P; ip layouts; usable TCP flows) on malware test flows
  * cost: MACs per flow for the decision and for decision + family naming, raw and at 99% benign prevalence
  * check: tiered_CO clears are a subset of BAG clears (clean, header and packet attacks)
Members: 'cns29' (CNS-29 weights, original runs, seeds 0-2), 'base' (run.py ce + mask), 'gate' (run.py gate loss).

  python code/bi/x_ext.py --run mcfp --seed 3 --members base
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score

HERE = Path(__file__).resolve().parent
_ROOT = Path(os.environ.get("CNS_OUT", Path.home() / "sud" / "cns"))
for _k, _v in (("SPRINT_WEIGHTS", "weights"), ("SPRINT_CACHE", "cache"), ("SPRINT_RESULTS", "results/prev")):
    os.environ.setdefault(_k, str(_ROOT / _v))  # CNS-29 weights for --members cns29 (as the E5 lane)
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "prev" / "sprint"))
import e5_tiered as E5  # noqa: E402  (c_features, load_net)
import run as R  # noqa: E402
import tier0 as T0  # noqa: E402

L, T = R.L, R.T
PREV = 0.99  # benign prevalence for the re-weighted cost


def members(run, seed, fam):
    if fam == "cns29":
        import common as C
        return C.existing(run, "random", seed, "ce"), C.existing(run, "random", seed, "mask"), True
    if fam == "base":
        return (R.OUT / "models" / f"{run}_random_mobilenetv2_ce_s{seed}.pt",
                R.OUT / "models" / f"{run}_random_mobilenetv2_mask_s{seed}.pt", False)
    if fam == "gate":
        return (R.OUT / "models" / f"{run}_random_mobilenetv2_gate_s{seed}.pt",
                R.OUT / "models" / f"{run}_random_mobilenetv2_gate_B_s{seed}.pt", False)
    raise SystemExit(fam)


def row_sources(orig, kind, only):
    """For packet attack `kind` (add2 / split1), the original row each output row comes from: [N, 5] int.
    Mirrors attacks.add_packets(copies=2) and attacks.resegment(size=1)."""
    A, M = R.A, R.MM
    n = len(orig)
    src = np.tile(np.arange(M.PACKETS), (n, 1))
    ihl, doff, flags, usable = M.layout(orig.copy())
    for i in np.flatnonzero(usable & only):
        if kind == "add2":
            bare = [k for k in range(M.PACKETS) if doff[i, k] and flags[i, k] == M.ACK
                    and not A.has_data(orig[i, k], int(ihl[i, k]), int(doff[i, k]))]
            k = bare[0] if bare else 0
            s = (list(range(k + 1)) + [k] * 2 + list(range(k + 1, M.PACKETS)))[:M.PACKETS]
        else:
            first = [k for k in range(M.PACKETS) if doff[i, k] and A.has_data(orig[i, k], int(ihl[i, k]), int(doff[i, k]))]
            if not first:
                continue
            k = first[0]
            total = int.from_bytes(orig[i, k, 2:4].tobytes(), "big") - int(ihl[i, k]) - int(doff[i, k])
            pieces = min(M.PACKETS - k, total)
            s = (list(range(k)) + [k] * pieces + list(range(k + 1, M.PACKETS)))[:M.PACKETS]
        src[i, :len(s)] = s
    return src


def remap_meta(meta_rows, src):
    if meta_rows is None or "dirs" not in meta_rows:
        return meta_rows
    m = meta_rows.copy()
    out = []
    for d, s in zip(m["dirs"].astype(str).to_numpy(), src):
        out.append("".join(d[j] if j < len(d) else "0" for j in s))
    m["dirs"] = out
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--members", default="base", choices=["cns29", "base", "gate"])
    a = ap.parse_args()
    t0 = time.time()
    layout = R.LAYOUT.get(a.run, "ip")
    meta, X = R.load(a.run)
    classes = sorted(meta["class"].unique())
    k = len(classes)
    bc = np.isin(classes, list(R.BENIGN))
    first_benign = int(np.flatnonzero(bc)[0])
    y = meta["class"].map({c: i for i, c in enumerate(classes)}).to_numpy()
    tr, te = R.split(meta, "random", a.seed)
    X3 = np.asarray(X).reshape(len(X), 5, 320)
    Xte, yte = X3[te], y[te]
    yb = bc[yte]
    metate = meta.iloc[te]
    name = f"x_{a.run}_s{a.seed}_{a.members}"
    fF, fB, old = members(a.run, a.seed, a.members)
    for f in (fF, fB):
        if not Path(f).exists():
            raise SystemExit(f"missing member weights {f}")
    F = E5.load_net(fF, k, layout, False, old)
    B = E5.load_net(fB, k, layout, True, old)
    zF = lambda Z: T.logits_of(F, Z.reshape(len(Z), 5, 320), 2048)
    zB = lambda Z: T.logits_of(B, Z.reshape(len(Z), 5, 320), 2048)
    import xgboost as xgb
    cm = xgb.XGBClassifier(n_estimators=200, max_depth=6, learning_rate=0.1, tree_method="hist", random_state=a.seed,
                           n_jobs=int(os.environ.get("CNS_THREADS", 16)))
    cm.fit(E5.c_features(X3[tr], layout), y[tr], sample_weight=L.class_weights(y[tr], k)[y[tr]])
    zC = lambda Z: np.log(np.maximum(cm.predict_proba(E5.c_features(Z, layout)), 1e-9))
    # ---- tier 0 (as E5), thresholds at TARGET 0.005 (loose) and 0.001 (strict)
    rng = np.random.default_rng(a.seed)
    trp = rng.permutation(tr)
    nv = len(trp) // 5
    va, tr2 = trp[:nv], trp[nv:]
    ids_all = T0.vocab_ids(T0.tokens(X3, meta, layout))
    mk = T0.Markov(k).fit(ids_all[tr2], y[tr2])

    def llr_of(ids):
        ll = mk.cum_loglik(ids)
        return ll[..., bc].max(-1) - ll[..., ~bc].max(-1)
    llr_va = llr_of(ids_all[va])
    thr = {}
    for tag, target in (("loose", 0.005), ("strict", 0.001), ("xstrict", 0.0002)):  # xstrict: PREREG Z2
        keep = T0.TARGET
        T0.TARGET = target
        thr[tag] = T0.fit_thresholds(llr_va, bc[y[va]])
        T0.TARGET = keep

    def tier0(Z, metarows):
        llr = llr_of(T0.vocab_ids(T0.tokens(Z, metarows, layout)))
        out = {}
        for tag, (A_, B_) in thr.items():
            out[tag] = T0.sprt_decide(llr, A_, B_)
        return out  # tag -> (dec [-1 defer, 0 convict, 1 clear], packets used)

    def top_bad(z):
        return np.where(bc, -np.inf, z).argmax(1)

    def pipeline(d0, pb, pf, pcc, lf, lc, label):
        conv0 = d0 == 0
        convB = (d0 == -1) & ~bc[pb]
        cand = (d0 == 1) | ((d0 == -1) & bc[pb])
        veto_f = cand & ~bc[pf]
        veto_c = cand & bc[pf] & ~bc[pcc]
        pred = np.full(len(d0), -1)
        if label == "C":  # E5-1
            pred = np.where(conv0, top_bad(lc), pred)
            pred = np.where(convB, pb, pred)
        else:  # F names every blind-convicted flow
            pred = np.where(conv0 | convB, top_bad(lf), pred)
        pred = np.where(cand & ~veto_f & ~veto_c, np.where(d0 == -1, pb, first_benign), pred)
        pred = np.where(veto_f, pf, pred)
        pred = np.where(veto_c, pcc, pred)
        return pred, cand, conv0 | convB

    def all_preds(Z, metarows, folds=None):
        lf, lb, lc = zF(Z), zB(Z), zC(Z)
        pf, pb, pcc = lf.argmax(1), lb.argmax(1), lc.argmax(1)
        d = tier0(Z, metarows)
        dl, ds = d["loose"][0], d["strict"][0]
        dco = np.where(ds == 0, 0, -1)
        # PREREG Z2: tier-0 target per cross-fit fold (chosen on the other half of the clean test flows); 'off' defers all
        dau = np.full(len(Z), -1)
        uau = np.zeros(len(Z))
        if folds is not None:
            for f_ in (0, 1):
                tag = AUTO[f_]
                if tag != "off":
                    dau = np.where(folds == f_, d[tag][0], dau)
                    uau = np.where(folds == f_, d[tag][1], uau)
        pbag = np.where(bc[pf] & ~bc[pb], pb, pf)
        pbag = np.where(bc[pbag] & ~bc[pcc], pcc, pbag)
        out = {"BAG": (pbag, None, None),
               "tiered": pipeline(dl, pb, pf, pcc, lf, lc, "C"),
               "tiered_FL": pipeline(dl, pb, pf, pcc, lf, lc, "F"),
               "tiered_FL_strict": pipeline(ds, pb, pf, pcc, lf, lc, "F"),
               "tiered_CO": pipeline(dco, pb, pf, pcc, lf, lc, "F"),
               "tiered_FL_auto": pipeline(dau, pb, pf, pcc, lf, lc, "F"),
               "F": (pf, None, None), "B": (pb, None, None), "C": (pcc, None, None)}
        return out, {"loose": d["loose"], "strict": d["strict"], "CO": (dco, d["strict"][1]), "auto": (dau, uau)}, pb

    # ---- PREREG Z2: choose tier-0 target per fold on the other half (tier-0 acc on resolved >= B's on same flows)
    fold = np.zeros(len(te), int)
    rng_f = np.random.default_rng(7000 + a.seed)
    for c in np.unique(yte):
        ii = rng_f.permutation(np.flatnonzero(yte == c))
        fold[ii[1::2]] = 1
    d_clean = tier0(Xte, metate)
    pb_clean = zB(Xte).argmax(1)
    AUTO = {}
    auto_log = {}
    for f_ in (0, 1):
        cal = fold != f_
        AUTO[f_] = "off"
        for tag in ("loose", "strict", "xstrict"):
            d0_ = d_clean[tag][0]
            r0_ = (d0_ >= 0) & cal
            acc0 = float(((d0_ == 1) == yb)[r0_].mean()) if r0_.any() else float("nan")
            accb = float((bc[pb_clean] == yb)[r0_].mean()) if r0_.any() else float("nan")
            auto_log[f"fold{f_}_{tag}"] = [acc0, accb, int(r0_.sum())]
            if r0_.any() and acc0 >= accb:
                AUTO[f_] = tag
                break

    P, D, pb = all_preds(Xte, metate, fold)
    res = {"name": name, "run": a.run, "seed": a.seed, "members": a.members, "layout": layout,
           "auto_choice": [AUTO[0], AUTO[1]], "auto_log": auto_log,
           "weights": [str(fF), str(fB)], "tier0_thresholds": thr, "n_test": int(len(te))}
    for m, (p, _, _) in P.items():
        res[m] = {"macro_f1": 100 * f1_score(yte, p, average="macro"),
                  "binary_macro_f1": 100 * f1_score(yb, bc[p], average="macro"),
                  "benign_recall": 100 * float((bc[p] & yb).sum() / max(yb.sum(), 1)),
                  "attack_recall": 100 * float((~bc[p] & ~yb).sum() / max((~yb).sum(), 1))}
    # tier-0 vs B on resolved flows (P4 / X2)
    for tag in ("loose", "strict", "auto"):
        d0, used = D[tag]
        r0 = d0 >= 0
        res[f"tier0_{tag}"] = {"coverage": 100 * float(r0.mean()), "clear_share": 100 * float((d0 == 1).mean()),
                               "convict_share": 100 * float((d0 == 0).mean()),
                               "acc_resolved": 100 * float(((d0 == 1) == yb)[r0].mean()) if r0.any() else float("nan"),
                               "B_acc_same_flows": 100 * float((bc[pb] == yb)[r0].mean()) if r0.any() else float("nan"),
                               "packets": float(used[r0].mean()) if r0.any() else float("nan")}
    # ---- cost per flow
    pF_, mF = T.size_of(F)
    pB_, mB = T.size_of(B)
    cost = {"F_macs": mF, "B_macs": mB, "BAG": {"decision": mF + mB, "named": mF + mB,
                                                "decision_prev99": mF + mB, "named_prev99": mF + mB}}
    for m in ("tiered", "tiered_FL", "tiered_FL_strict", "tiered_CO", "tiered_FL_auto"):
        _, cand, conv = P[m]
        d0 = {"tiered": D["loose"][0], "tiered_FL": D["loose"][0], "tiered_FL_strict": D["strict"][0], "tiered_CO": D["CO"][0],
              "tiered_FL_auto": D["auto"][0]}[m]
        dec = (d0 == -1) * mB + cand * mF
        named = dec + (conv * mF if m != "tiered" else 0)
        mix = lambda v: PREV * float(v[yb].mean()) + (1 - PREV) * float(v[~yb].mean())
        cost[m] = {"decision": float(dec.mean()), "named": float(np.mean(named)),
                   "decision_prev99": mix(dec), "named_prev99": mix(named)}
        for kk in list(cost[m]):
            cost[m][kk + "_reduction_pct"] = 100 * (1 - cost[m][kk] / (mF + mB))
    res["cost"] = cost
    # ---- subset check (tiered_CO clears within BAG clears)
    sub_viol = {"clean": int((bc[P["tiered_CO"][0]] & ~bc[P["BAG"][0]]).sum())}
    clean_conv = {m: ~bc[p] for m, (p, _, _) in P.items()}
    # ---- header attacks (T_H)
    suite = R.attack_suite(Xte, yb, layout, a.seed)
    viol = 0
    for atk, (forged, idx) in suite.items():
        orig = Xte[idx]
        cl = {m: np.zeros(len(idx), bool) for m in P}
        reached = np.zeros(len(idx), bool)
        sv = 0
        for d in range(len(forged)):
            Z = forged[d]
            ch = (Z != orig).any((1, 2))
            reached |= ch
            same_b = (R.zero_m_np(Z, layout) == R.zero_m_np(orig, layout)).all((1, 2))
            t_new, t_old = T0.tokens(Z, None, layout)[..., [0, 2, 3]], T0.tokens(orig, None, layout)[..., [0, 2, 3]]
            viol += int((~same_b).sum() + (~(t_new == t_old).all((1, 2))).sum())
            Pz, _, _ = all_preds(Z, metate.iloc[idx], fold[idx])
            for m, (p, _, _) in Pz.items():
                cl[m] |= bc[p] & ch
            sv += int((bc[Pz["tiered_CO"][0]] & ~bc[Pz["BAG"][0]] & ch).sum())
        sub_viol[f"header_{atk}"] = sv
        r = {m: 100 * float(v[reached].mean()) if reached.any() else float("nan") for m, v in cl.items()}
        for m in ("tiered", "tiered_FL", "tiered_FL_strict", "tiered_CO", "tiered_FL_auto"):
            cand = P[m][1][idx]
            r[f"{m}_bound"] = 100 * float(cand[reached].mean()) if reached.any() else float("nan")
            r[f"{m}_exceeded"] = bool(r[m] > r[f"{m}_bound"] + 1e-9)
        r["n_reached"] = int(reached.sum())
        res[f"header_{atk}"] = r
    res["bound_input_violations"] = viol
    # ---- packet attacks (T_P), ip layouts
    if layout == "ip":
        mal = ~yb
        for pk, fn in (("add2", lambda Z: R.A.add_packets(Z, 2, only=mal)), ("split1", lambda Z: R.A.resegment(Z, 1, only=mal))):
            Z = fn(Xte)
            ch = (Z != Xte).any((1, 2)) & mal
            src = row_sources(Xte, pk, mal)
            Pz, _, _ = all_preds(Z, remap_meta(metate, src), fold)
            r = {"n": int(ch.sum())}
            for m, (p, _, _) in Pz.items():
                c = bc[p] & ch
                r[m] = 100 * float(c[ch].mean()) if ch.any() else float("nan")
                base = ch & clean_conv[m]
                r[m + "_cond"] = 100 * float(c[base].mean()) if base.any() else float("nan")
            sub_viol[f"packet_{pk}"] = int((bc[Pz["tiered_CO"][0]] & ~bc[Pz["BAG"][0]] & ch).sum())
            res[f"packet_{pk}"] = r
    res["CO_subset_of_BAG_violations"] = sub_viol
    res["seconds"] = round(time.time() - t0)
    (R.OUT / "results" / f"{name}.json").write_text(json.dumps(res, indent=1, default=float))
    for m in P:
        print(f"  {m:17s} F1 {res[m]['macro_f1']:6.2f} bin {res[m]['binary_macro_f1']:6.2f} benRec {res[m]['benign_recall']:6.2f}  "
              + " ".join(f"{atk}:{res['header_' + atk][m]:.2f}" for atk in suite)
              + ("  " + " ".join(f"{pk}:{res['packet_' + pk][m]:.1f}" for pk in ("add2", "split1")) if layout == "ip" else ""))
    print("  cost", {m: round(v["decision_prev99_reduction_pct"], 1) for m, v in cost.items() if isinstance(v, dict) and m != "BAG"},
          "subset viol", sub_viol, "input viol", viol, f"{res['seconds']}s", flush=True)


if __name__ == "__main__":
    main()
