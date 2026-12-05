"""E5: the tiered system versus BAG, masking (B), F alone and C alone, on one run x split x seed.

Members: F (MobileNetV2 ce / host-split rule loss), B (MobileNetV2 mask / host-split rule loss --blind), C (XGBoost,
200 rounds depth 6, on 41 length/flag numbers for ip layouts as in CNS-29 c1_length_view, on one-hot tier-0 tokens
for pfcp), tier 0 = Markov + SPRT (tier0.py, thresholds fixed on validation).
Weights: earlier runs on the random split use the CNS-29 saved weights (prev pipeline, identical split function);
everything else uses models/ from run.py.

Tiered verdict (PREREG E5 + amendment E5-1): tier 0 convicts -> malware (class = C's top malware class); tier 0 clears -> candidate benign;
tier 0 defers -> B decides; candidate-benign flows go to tier 2 where F or C may veto (their top malware class).
BAG: cleared only if F, B and C all say benign (class from the first flagging member, F first).
Header attacks a/b(/m): forged copies of 2,000 malware test flows; a method clears a flow if some draw is called
benign. Bound: tiers 0/1 inputs compared byte by byte between clean and forged (must be identical).

  python code/bi/e5_tiered.py --run mcfp --split random --seed 0
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import f1_score

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "prev" / "sprint"))
import run as R  # noqa: E402
import tier0 as T0  # noqa: E402

L, T = R.L, R.T
RULE = {"5gad2022": "gdro", "ciciot2022": "gdro", "iot23": "hbdann", "mcfp": "hbdann", "mcfp_strict": "hbdann",
        "tii_ssrc23": "hbdann", "pfcp5gc": "hbdann", "sage5g_pfcp": "gdro", "nidd": "gdro"}
OLD = {"5gad2022", "mcfp", "mcfp_strict", "ciciot2022", "tii_ssrc23", "iot23", "ustc"}


def c_features(X, layout):
    if layout == "ip":
        import c1_length_view as C1
        return C1.features(X)
    tok = T0.tokens(X, None, layout)
    return T0.onehot(tok, [2, 2, 16, 300])


def load_net(path, k, layout, blind, old):
    if old:
        net = T.FlowNet("mobilenetv2", k, masked=blind)
    else:
        net = R.MaskedNet("mobilenetv2", k, layout, blind)
    net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return net.to(L.DEVICE).eval()


def latency(fn, X, reps=5):
    ts = []
    for _ in range(reps):
        t = time.perf_counter()
        fn(X)
        ts.append(time.perf_counter() - t)
    return 1e6 * float(np.median(ts)) / len(X)  # microseconds per flow


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--split", default="random")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--sgr", action="store_true",
                    help="Amendment Q8: selective guaranteed risk for tier 0 (output suffix _sgr)")
    ap.add_argument("--sgr2", action="store_true",
                    help="Amendment Q8b: as --sgr, but a setting that resolves no validation flows is vacuously certified (suffix _sgr2)")
    a = ap.parse_args()
    if a.sgr2:
        a.sgr = True
    t0 = time.time()
    layout = R.LAYOUT.get(a.run, "ip")
    meta, X = R.load(a.run)
    classes = sorted(meta["class"].unique())
    k = len(classes)
    bc = np.isin(classes, list(R.BENIGN))
    y = meta["class"].map({c: i for i, c in enumerate(classes)}).to_numpy()
    tr, te = R.split(meta, a.split, a.seed)
    X3 = np.asarray(X).reshape(len(X), 5, 320)
    Xte, yte = X3[te], y[te]
    name = f"e5_{a.run}_{a.split}_s{a.seed}" + ("_sgr2" if a.sgr2 else "_sgr" if a.sgr else "")
    # ---- members
    old = a.run in OLD and a.split == "random"
    if old:
        import common as C
        fF, fB = C.existing(a.run, "random", a.seed, "ce"), C.existing(a.run, "random", a.seed, "mask")
    else:
        loss = "ce" if a.split == "random" else RULE.get(a.run, "ce")
        fF = R.OUT / "models" / f"{a.run}_{a.split}_mobilenetv2_{loss}_s{a.seed}.pt"
        fB = (R.OUT / "models" / f"{a.run}_{a.split}_mobilenetv2_mask_s{a.seed}.pt" if a.split == "random"
              else R.OUT / "models" / f"{a.run}_{a.split}_mobilenetv2_{loss}_B_s{a.seed}.pt")
    for f in (fF, fB):
        if not Path(f).exists():
            raise SystemExit(f"missing member weights {f}")
    F = load_net(fF, k, layout, False, old)
    B = load_net(fB, k, layout, True, old)
    zF = lambda Z: T.logits_of(F, Z.reshape(len(Z), 5, 320), 2048)
    zB = lambda Z: T.logits_of(B, Z.reshape(len(Z), 5, 320), 2048)
    import xgboost as xgb
    cm = xgb.XGBClassifier(n_estimators=200, max_depth=6, learning_rate=0.1, tree_method="hist", random_state=a.seed,
                           n_jobs=int(os.environ.get("CNS_THREADS", 16)))
    cm.fit(c_features(X3[tr], layout), y[tr], sample_weight=L.class_weights(y[tr], k)[y[tr]])
    zC = lambda Z: np.log(np.maximum(cm.predict_proba(c_features(Z, layout)), 1e-9))
    # tier 0: Markov+SPRT, thresholds on a validation part of training (same as tier0.py)
    rng = np.random.default_rng(a.seed)
    trp = rng.permutation(tr)
    nv = len(trp) // 5
    va, tr2 = trp[:nv], trp[nv:]
    tok_all = T0.tokens(X3, meta, layout)
    ids_all = T0.vocab_ids(tok_all)
    mk = T0.Markov(k).fit(ids_all[tr2], y[tr2])

    def t0_dec(ids):
        ll = mk.cum_loglik(ids)
        llr = ll[..., bc].max(-1) - ll[..., ~bc].max(-1)
        return llr, ll[:, -1]
    llr_va, _ = t0_dec(ids_all[va])
    A_, B_ = T0.fit_thresholds(llr_va, bc[y[va]])
    sgr = None
    if a.sgr:
        # Amendment Q8 (selective classification with guaranteed risk, Geifman & El-Yaniv 2017; fixed-sequence LTT):
        # widen the SPRT bounds by s (strict -> lenient); the smallest s whose tier-0 error on the validation flows it
        # resolves has a Clopper-Pearson upper bound <= R_STAR (alpha 0.05) is used. Validation flows are held out of
        # the Markov fit. s = inf (tier 0 off) if none certifies.
        from scipy.stats import beta as _Beta
        R_STAR, SHIFTS = 0.005, [64.0, 32.0, 16.0, 8.0, 4.0, 2.0, 1.0, 0.5, 0.0]
        yv = bc[y[va]]
        best = None
        for s_ in SHIFTS:
            dv, _ = T0.sprt_decide(llr_va, A_ + s_, B_ - s_)
            r_ = dv >= 0
            n_, e_ = int(r_.sum()), int(((dv == 1) != yv)[r_].sum())
            ub_ = (0.0 if a.sgr2 else 1.0) if n_ == 0 else (1.0 if e_ >= n_ else float(_Beta.ppf(0.95, e_ + 1, n_ - e_)))
            if ub_ <= R_STAR:
                best = (s_, n_, e_, ub_)
            else:
                break
        if best is None:
            A_, B_ = np.inf, -np.inf
            sgr = {"shift": None, "certified": False}
        else:
            A_, B_ = A_ + best[0], B_ - best[0]
            sgr = {"shift": best[0], "val_resolved": best[1], "val_errors": best[2], "val_cp_upper": best[3], "certified": True}
        sgr["r_star"] = R_STAR

    def tier0(Z, metarows):
        ids = T0.vocab_ids(T0.tokens(Z, metarows, layout))
        llr, ll = t0_dec(ids)
        dec, used = T0.sprt_decide(llr, A_, B_)
        mal_cls = np.where(bc, -np.inf, ll).argmax(1)
        return dec, used, mal_cls

    # ---- compose on clean test flows
    metate = meta.iloc[te]
    lf, lb, lc = zF(Xte), zB(Xte), zC(Xte)
    pf, pb, pcc = lf.argmax(1), lb.argmax(1), lc.argmax(1)
    d0, used0, m0 = tier0(Xte, metate)

    def top_bad(z):
        return np.where(bc, -np.inf, z).argmax(1)

    def tiered(d0, m0, pb, pf, pcc, lf, lc, lb):
        # Amendment E5-1: a tier-0 conviction takes its class from C's top malware class (C is blind and cheap);
        # tier 0 itself only decides benign vs malware.
        pred = np.where(d0 == 0, top_bad(lc), -1)
        cand = (d0 == 1) | ((d0 == -1) & bc[pb])
        pred = np.where((d0 == -1) & ~bc[pb], pb, pred)
        veto_f = cand & ~bc[pf]
        veto_c = cand & bc[pf] & ~bc[pcc]
        benign_cls = np.where(d0 == -1, pb, np.flatnonzero(bc)[0])
        pred = np.where(cand & ~veto_f & ~veto_c, benign_cls, pred)
        pred = np.where(veto_f, pf, pred)
        pred = np.where(veto_c, pcc, pred)
        return pred, cand

    def bag(pf, pb, pcc):
        pred = pf.copy()
        pred = np.where(bc[pred] & ~bc[pb], pb, pred)
        pred = np.where(bc[pred] & ~bc[pcc], pcc, pred)
        return pred

    pt, cand = tiered(d0, m0, pb, pf, pcc, lf, lc, lb)
    pbag = bag(pf, pb, pcc)
    # EXPLORATORY (not a registered pass-mark test): flows the blind pipeline convicts take F's top malware class
    # ("headers may convict": F only names the family of an already-convicted flow, it can never clear one)
    conv = ~bc[pt] & ~cand
    pt_fl = np.where(conv, top_bad(lf), pt)
    preds = {"tiered": pt, "tiered_Flabel_exploratory": pt_fl, "BAG": pbag, "F": pf, "B": pb, "C": pcc, "F+B": np.where(bc[pf] & ~bc[pb], pb, pf)}
    res = {"name": name, "run": a.run, "split": a.split, "seed": a.seed, "layout": layout, "weights": [str(fF), str(fB)],
           "tier0_thresholds": [A_, B_], "n_test": int(len(te)), "sgr": sgr}
    yb = bc[yte]
    for m, p in preds.items():
        res[m] = {"macro_f1": 100 * f1_score(yte, p, average="macro"),
                  "binary_macro_f1": 100 * f1_score(yb, bc[p], average="macro"),
                  "benign_recall": 100 * (bc[p] & yb).sum() / max(yb.sum(), 1),
                  "fpr": 100 * (~bc[p] & yb).sum() / max(yb.sum(), 1),
                  "attack_recall": 100 * (~bc[p] & ~yb).sum() / max((~yb).sum(), 1),
                  "per_class_recall": {classes[c]: 100 * float((p[yte == c] == c).mean()) for c in np.unique(yte) if not bc[c]}}
    share = {"tier0_convict": float((d0 == 0).mean()), "tier0_clear": float((d0 == 1).mean()),
             "tier1": float((d0 == -1).mean()), "tier2": float(cand.mean())}
    res["share"] = share
    res["packets_to_decision_tier0_resolved"] = float(used0[d0 >= 0].mean()) if (d0 >= 0).any() else float("nan")
    # tier-0-resolved flows: accuracy vs B on the same flows (P4)
    r0 = d0 >= 0
    res["tier0_vs_B_on_resolved"] = {"tier0_acc": 100 * float(((d0 == 1) == yb)[r0].mean()) if r0.any() else float("nan"),
                                     "B_acc": 100 * float((bc[pb] == yb)[r0].mean()) if r0.any() else float("nan"),
                                     "n_resolved": int(r0.sum()), "tier0_errors": int(((d0 == 1) != yb)[r0].sum()),
                                     "B_errors": int((bc[pb] != yb)[r0].sum())}
    # ---- header attacks
    suite = R.attack_suite(Xte, yb, layout, a.seed)
    viol = 0
    for atk, (forged, idx) in suite.items():
        orig = Xte[idx]
        cl = {m: np.zeros(len(idx), bool) for m in ("tiered", "BAG", "F", "B", "F+B", "C")}
        reached = np.zeros(len(idx), bool)
        for d in range(len(forged)):
            Z = forged[d]
            ch = (Z != orig).any((1, 2))
            reached |= ch
            # bound premise: blind inputs unchanged
            same_b = (R.zero_m_np(Z, layout) == R.zero_m_np(orig, layout)).all((1, 2))
            t_new, t_old = T0.tokens(Z, None, layout)[..., [0, 2, 3]], T0.tokens(orig, None, layout)[..., [0, 2, 3]]
            same_t0 = (t_new == t_old).all((1, 2))
            same_c = (c_features(Z, layout) == c_features(orig, layout)).all(1)
            viol += int((~same_b).sum() + (~same_t0).sum())
            res.setdefault("C_input_changed", 0)
            res["C_input_changed"] += int((~same_c).sum())
            lfz, lbz, lcz = zF(Z), zB(Z), zC(Z)
            pfz, pbz, pcz = lfz.argmax(1), lbz.argmax(1), lcz.argmax(1)
            # erratum E5-E1: same metadata as the clean pass (packet directions come from addresses, which are not in M);
            # passing None here silently dropped directions for runs whose metadata has `dirs` (new-converter runs)
            dz, _, mz = tier0(Z, metate.iloc[idx])
            ptz, _ = tiered(dz, mz, pbz, pfz, pcz, lfz, lcz, lbz)
            for m, p in (("tiered", ptz), ("BAG", bag(pfz, pbz, pcz)), ("F", pfz), ("B", pbz), ("C", pcz),
                         ("F+B", np.where(bc[pfz] & ~bc[pbz], pbz, pfz))):
                cl[m] |= bc[p] & ch
        # blind-pipeline miss rate on the same flows (the bound for tiered): flows tiers 0/1 clear as recorded
        blind_clear = ((d0 == 1) | ((d0 == -1) & bc[pb]))[idx]
        res[f"attack_{atk}"] = {m: 100 * float(v[reached].mean()) if reached.any() else float("nan") for m, v in cl.items()}
        res[f"attack_{atk}"]["bound_blind_pipeline_miss"] = 100 * float(blind_clear[reached].mean()) if reached.any() else float("nan")
        res[f"attack_{atk}"]["bound_exceeded"] = bool(res[f"attack_{atk}"]["tiered"] > res[f"attack_{atk}"]["bound_blind_pipeline_miss"] + 1e-9)
        res[f"attack_{atk}"]["n_reached"] = int(reached.sum())
    res["bound_input_violations"] = viol
    # ---- cost
    pF, mF = T.size_of(F)
    pB, mB = T.size_of(B)
    n_trees = int(cm.get_booster().num_boosted_rounds()) * k
    res["cost"] = {"F_params": pF, "F_macs": mF, "B_params": pB, "B_macs": mB, "C_trees": n_trees,
                   "BAG_macs_per_flow": mF + mB, "tiered_macs_per_flow": share["tier1"] * mB + share["tier2"] * mF,
                   "tiered_C_calls_per_flow": share["tier2"] + share["tier0_convict"], "BAG_C_calls_per_flow": 1.0}
    res["cost"]["mac_reduction_pct"] = 100 * (1 - res["cost"]["tiered_macs_per_flow"] / res["cost"]["BAG_macs_per_flow"])
    fl_macs = share["tier1"] * mB + (share["tier2"] + float(conv.mean())) * mF
    res["cost"]["tiered_Flabel_macs_per_flow"] = fl_macs
    res["cost"]["tiered_Flabel_mac_reduction_pct"] = 100 * (1 - fl_macs / (mF + mB))
    sub = Xte[:1000]
    torch.set_num_threads(12)
    dev = L.DEVICE
    lat = {}
    for tag in ("gpu", "cpu12"):
        if tag == "cpu12":
            F.cpu(); B.cpu()
        lat[tag] = {"F": latency(zF, sub), "B": latency(zB, sub)}
    lat["cpu12"]["C"] = latency(zC, sub)
    lat["cpu12"]["tier0"] = latency(lambda Z: tier0(Z, None), sub)
    lat["note"] = "microseconds per flow, batch of 1,000, median of 5; GPU shared with other users' jobs"
    for tag in ("gpu", "cpu12"):
        c = lat[tag]
        cc = lat["cpu12"]["C"]
        c["BAG"] = c["F"] + c["B"] + cc
        c["tiered_expected"] = lat["cpu12"]["tier0"] + share["tier1"] * c["B"] + share["tier2"] * (c["F"] + cc) + share["tier0_convict"] * cc
    res["latency_us_per_flow"] = lat
    res["seconds"] = round(time.time() - t0)
    (R.OUT / "results" / f"{name}.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps({k_: res[k_] for k_ in ("name", "share", "bound_input_violations")}, default=float))
    for m in ("tiered", "tiered_Flabel_exploratory", "BAG", "F", "B", "C"):
        print(f"  {m:7s} F1 {res[m]['macro_f1']:.2f} binF1 {res[m]['binary_macro_f1']:.2f} benRec {res[m]['benign_recall']:.2f}", end="")
        print("  " + " ".join(f"{atk}:{res['attack_' + atk].get(m, float('nan')):.2f}" for atk in suite))
    print("  bound:", {atk: res['attack_' + atk]["bound_blind_pipeline_miss"] for atk in suite}, "macs -%", round(res["cost"]["mac_reduction_pct"], 1))


if __name__ == "__main__":
    main()
