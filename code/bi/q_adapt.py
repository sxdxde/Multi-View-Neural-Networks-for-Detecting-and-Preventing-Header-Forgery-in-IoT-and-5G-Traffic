"""Amendment A1 (reviewer risk 2): an adaptive attacker that goes beyond header forgery.

Threat model T_A (white-box on the data, query access to the gate verdict): the attacker (i) forges every mutable field
from a benign donor (T_H, attack a), then (ii) replaces a fraction r of the PAYLOAD bytes of each packet by the bytes of
a benign donor flow (blind-visible edits: they change z(x) and the length features, so the proof gives no bound), trying
D = 8 donors per flow and succeeding if any draw is cleared. r = 0 is the plain T_H attack. Reported for each r:
clearance by F alone, by B and C (the blind pair), by BAG, and the mean number of payload bytes the attacker had to
overwrite (a proxy for functionality destroyed). Members are run.py ce/mask nets and XGBoost C, all argmax (BAG).

  python code/bi/q_adapt.py --run iot23 --seed 6   -> results/q_adapt_<run>_s<seed>.json
"""
import argparse
import json
import time

import numpy as np

import x_ext as X
from x_ext import E5, R, T, L

RS = [0.0, 0.05, 0.1, 0.25, 0.5, 0.75, 1.0]
DRAWS = 8


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--seed", type=int, default=6)
    ap.add_argument("--dec", action="store_true", help="members trained with decoy-prefix augmentation (A3)")
    a = ap.parse_args()
    t0 = time.time()
    layout = R.LAYOUT.get(a.run, "ip")
    meta, Xall = R.load(a.run)
    classes = sorted(meta["class"].unique())
    k = len(classes)
    bc = np.isin(classes, list(R.BENIGN))
    y = meta["class"].map({c: i for i, c in enumerate(classes)}).to_numpy()
    tr, te = R.split(meta, "random", a.seed)
    X3 = np.asarray(Xall).reshape(len(Xall), 5, 320)
    Xte, yte = X3[te], y[te]
    yb = bc[yte]
    md = R.OUT / "models"
    sf, sb = ("ced", "maskd") if a.dec else ("ce", "mask")
    F = E5.load_net(md / f"{a.run}_random_mobilenetv2_{sf}_s{a.seed}.pt", k, layout, False, False)
    B = E5.load_net(md / f"{a.run}_random_mobilenetv2_{sb}_s{a.seed}.pt", k, layout, True, False)
    import xgboost as xgb
    cm = xgb.XGBClassifier(n_estimators=200, max_depth=6, learning_rate=0.1, tree_method="hist", random_state=a.seed, n_jobs=16)
    Xc, yc = X3[tr], y[tr]
    if a.dec:
        Xc, yc, _ = R.decoy_augment(Xc, yc, np.zeros(len(yc)), bc, a.seed)
    cm.fit(E5.c_features(Xc, layout), yc, sample_weight=L.class_weights(yc, k)[yc])

    def clears(Z):
        cf = bc[T.logits_of(F, Z, 2048).argmax(1)]
        cb = bc[T.logits_of(B, Z, 2048).argmax(1)]
        cc = bc[cm.predict_proba(E5.c_features(Z, layout)).argmax(1)]
        return cf, cb & cc, cf & cb & cc

    suite = R.attack_suite(Xte, yb, layout, a.seed)
    forged, idx = suite["a"]
    base = forged[0]
    orig = Xte[idx]
    donors = Xte[yb]
    rng = np.random.default_rng(9100 + a.seed)
    res = {"run": a.run, "seed": a.seed, "n": int(len(idx)), "r": {}}
    for r in RS:
        cF = np.zeros(len(idx), bool); cBC = cF.copy(); cG = cF.copy(); changed = np.zeros(len(idx))
        for d in range(DRAWS):
            Z = base.copy()
            dn = donors[rng.integers(0, len(donors), len(idx))]
            sel = rng.random((len(idx), 5, 240)) < r
            pay = Z[:, :, 80:].copy()
            pay[sel] = dn[:, :, 80:][sel]
            Z[:, :, 80:] = pay
            f_, bc_, g_ = clears(Z)
            cF |= f_; cBC |= bc_; cG |= g_
            changed += (Z[:, :, 80:] != base[:, :, 80:]).sum((1, 2)) / DRAWS
        res["r"][str(r)] = {"F": 100 * float(cF.mean()), "blind_pair": 100 * float(cBC.mean()), "BAG": 100 * float(cG.mean()),
                           "payload_bytes_changed_mean": float(changed.mean()), "payload_bytes_total": 1200}
        print(a.run, a.seed, r, res["r"][str(r)], flush=True)
    # decoy prefix: the attacker sends q benign-looking packets first, so the first q rows of the 5-packet window are a
    # benign donor's packets (header AND payload, lengths included) and the attack's own packets fill the rest.
    res["decoy"] = {}
    for q in range(0, 5):
        cF = np.zeros(len(idx), bool); cBC = cF.copy(); cG = cF.copy()
        for d in range(DRAWS):
            Z = base.copy()
            dn = donors[rng.integers(0, len(donors), len(idx))]
            Z[:, :q] = dn[:, :q]
            if q:
                Z[:, q:] = base[:, : 5 - q]
            f_, bc_, g_ = clears(Z)
            cF |= f_; cBC |= bc_; cG |= g_
        res["decoy"][str(q)] = {"F": 100 * float(cF.mean()), "blind_pair": 100 * float(cBC.mean()), "BAG": 100 * float(cG.mean())}
        print(a.run, a.seed, "decoy", q, res["decoy"][str(q)], flush=True)
    cf_, cbc_, cg_ = clears(Xte)
    res["clean"] = {"BAG_benign_recall": 100 * float(cg_[yb].mean()), "BAG_malware_cleared": 100 * float(cg_[~yb].mean()),
                    "F_benign_recall": 100 * float(cf_[yb].mean())}
    res["seconds"] = round(time.time() - t0)
    (R.OUT / "results" / f"q_adapt_{a.run}_s{a.seed}{'_dec' if a.dec else ''}.json").write_text(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
