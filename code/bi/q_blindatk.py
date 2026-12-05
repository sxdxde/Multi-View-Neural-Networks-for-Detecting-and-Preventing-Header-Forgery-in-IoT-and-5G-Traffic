"""Amendment E3: an attacker who also edits packet LENGTHS, aimed at the blind members B and C (outside Proposition 1).

Proposition 1 covers rewrites of the mutable bytes M only. Lengths are not in M, so an attacker that changes them can move
the blind inputs z(x) and l(x). This experiment measures how far. For every attacked malware flow the attacker gets
query access to the gate: it draws 8 benign donor flows with the same per-packet TCP-flag sequence (as attack 'a'), copies
the donor's mutable fields (header forgery 'a') and, per packet, changes the IPv4 total length (and UDP length) to
  pad   : max(own, donor)   append random bytes only; the malware content is kept
  match : donor's length    truncate or pad to the donor's profile (an upper bound; content may be lost)
and the flow counts as cleared if ANY of the 8 draws is cleared (best-of-8, as in attacks b and m).
Reported per mode: clearance of F, of the blind pair B&C, of BAG, and the number of attacked flows reached.
  python code/bi/q_blindatk.py --run iot23 --seed 6  -> results/q_blindatk_<run>_s<seed>.json
"""
import argparse
import os
import json
import time

import numpy as np

import x_ext as X
from x_ext import E5, R, T, L

MM = R.MM
DRAWS = 8


def pkt_fields(r):
    ihl = (int(r[0]) & 15) * 4
    proto = int(r[9])
    doff = ((int(r[ihl + 12]) >> 4) * 4) if proto == 6 and ihl + 12 < 80 else (8 if proto == 17 else 0)
    total = int(r[2]) << 8 | int(r[3])
    return ihl, proto, doff, max(total - ihl - doff, 0)


def set_lengths(Xs, D, chosen, mode, rng):
    out = np.asarray(Xs).reshape(len(Xs), 5, 320).copy()
    D = np.asarray(D).reshape(len(D), 5, 320)
    for i in np.flatnonzero(chosen >= 0):
        for k in range(5):
            r, d = out[i, k], D[chosen[i], k]
            if not r[:80].any() or not d[:80].any() or (r[0] >> 4) != 4 or (d[0] >> 4) != 4:
                continue
            ihl, proto, doff, pay = pkt_fields(r)
            _, _, _, dpay = pkt_fields(d)
            new = max(pay, dpay) if mode == "pad" else dpay
            new = min(new, 65535 - ihl - doff)
            tot = ihl + doff + new
            r[2], r[3] = tot >> 8, tot & 255
            if proto == 17 and ihl + 5 < 80:
                r[ihl + 4], r[ihl + 5] = (new + 8) >> 8, (new + 8) & 255
            old_i, new_i = min(pay, 240), min(new, 240)
            if new_i > old_i:
                r[80 + old_i:80 + new_i] = rng.integers(0, 256, new_i - old_i, dtype=np.uint8)
            elif new_i < old_i:
                r[80 + new_i:80 + old_i] = 0
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--seed", type=int, default=6)
    a = ap.parse_args()
    t0 = time.time()
    layout = R.LAYOUT.get(a.run, "ip")
    if layout != "ip":
        raise SystemExit("ip layouts only")
    meta, Xall = R.load(a.run)
    classes = sorted(meta["class"].unique())
    k = len(classes)
    bc = np.isin(classes, list(R.BENIGN))
    y = meta["class"].map({c: i for i, c in enumerate(classes)}).to_numpy()
    tr, te = R.split(meta, "random", a.seed)
    X3 = np.asarray(Xall).reshape(len(Xall), 5, 320)
    Xte, yb = X3[te], bc[y[te]]
    md = R.OUT / "models"
    F = E5.load_net(md / f"{a.run}_random_mobilenetv2_{os.environ.get('CNS_FTAG','ce')}_s{a.seed}.pt", k, layout, False, False)
    B = E5.load_net(md / f"{a.run}_random_mobilenetv2_mask_s{a.seed}.pt", k, layout, True, False)
    import xgboost as xgb
    cm = xgb.XGBClassifier(n_estimators=200, max_depth=6, learning_rate=0.1, tree_method="hist", random_state=a.seed, n_jobs=16)
    cm.fit(E5.c_features(X3[tr], layout), y[tr], sample_weight=L.class_weights(y[tr], k)[y[tr]])

    def clears(Z):
        cf = bc[T.logits_of(F, Z, 512).argmax(1)]
        cb = bc[T.logits_of(B, Z, 512).argmax(1)]
        cc = bc[cm.predict_proba(E5.c_features(Z, layout)).argmax(1)]
        return cf, cb & cc, cf & cb & cc

    rng = np.random.default_rng(1000 + a.seed)
    mal = np.flatnonzero(~yb)
    sample = rng.permutation(mal)[:R.SAMPLE]
    donors = Xte[yb]
    Xs = Xte[sample]
    cf0, bl0, bag0 = clears(Xs)
    res = {"run": a.run, "seed": a.seed, "n_attacked": int(len(sample)),
           "clean": {"F": 100 * float(cf0.mean()), "blind": 100 * float(bl0.mean()), "BAG": 100 * float(bag0.mean())}}
    for mode in ("hdr", "pad", "match"):
        cl = np.zeros((3, len(sample)), bool)
        reached = np.zeros(len(sample), bool)
        for d in range(DRAWS):
            r2 = np.random.default_rng(300 + d)
            chosen = MM.choose_donors(Xs, donors, r2)
            Z = Xs if mode == "hdr" else set_lengths(Xs, donors, chosen, mode, r2)
            Z = MM.apply_mimicry(Z, donors, chosen, MM.STACK)
            ok = chosen >= 0
            reached |= ok
            for j, v in enumerate(clears(Z)):
                cl[j] |= v & ok
        res[mode] = {"reached": int(reached.sum()),
                     "F": 100 * float(cl[0][reached].mean()) if reached.any() else None,
                     "blind": 100 * float(cl[1][reached].mean()) if reached.any() else None,
                     "BAG": 100 * float(cl[2][reached].mean()) if reached.any() else None}
        print(a.run, mode, res[mode], flush=True)
    res["seconds"] = round(time.time() - t0)
    (R.OUT / "results" / f"q_blindatk{os.environ.get('CNS_FTAG','ce').replace('ce','',1) and '_aug' or ''}_{a.run}_s{a.seed}.json").write_text(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
