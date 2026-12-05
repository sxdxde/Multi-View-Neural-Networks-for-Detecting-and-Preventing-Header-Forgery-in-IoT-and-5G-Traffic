"""Amendment E4: which bytes do F and B read? Occlusion by byte offset.

For each byte offset o in 0..319, zero that offset in all five packets of every flow of a test sample (<=1500 malware,
<=1500 benign) and measure, for F (full) and B (blind), the mean absolute change of P(malware) and the share of flows whose
benign/malware verdict flips. Also per packet (zero a whole packet row). frac_M[o] is the share of sample flows in which
offset o lies in the mutable set M, so the importance mass in M is  sum_o delta[o] * frac_M[o] / sum_o delta[o].
  python code/bi/q_occl.py --run iot23 --seed 6  -> results/q_occl_<run>_s<seed>.json
"""
import argparse
import json
import time

import numpy as np
import torch

import x_ext as X
from x_ext import E5, R, T, L


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--seed", type=int, default=6)
    a = ap.parse_args()
    t0 = time.time()
    layout = R.LAYOUT.get(a.run, "ip")
    meta, Xall = R.load(a.run)
    classes = sorted(meta["class"].unique())
    k = len(classes)
    bc = np.isin(classes, list(R.BENIGN))
    y = meta["class"].map({c: i for i, c in enumerate(classes)}).to_numpy()
    _, te = R.split(meta, "random", a.seed)
    X3 = np.asarray(Xall).reshape(len(Xall), 5, 320)
    Xte, yb = X3[te], bc[y[te]]
    rng = np.random.default_rng(4000 + a.seed)
    idx = np.concatenate([rng.permutation(np.flatnonzero(~yb))[:1500], rng.permutation(np.flatnonzero(yb))[:1500]])
    S, sb = Xte[idx], yb[idx]
    md = R.OUT / "models"
    nets = {"F": E5.load_net(md / f"{a.run}_random_mobilenetv2_ce_s{a.seed}.pt", k, layout, False, False),
            "B": E5.load_net(md / f"{a.run}_random_mobilenetv2_mask_s{a.seed}.pt", k, layout, True, False)}

    def pm(net, Z):
        z = T.logits_of(net, Z, 512)
        z = z - z.max(1, keepdims=True)
        p = np.exp(z)
        p /= p.sum(1, keepdims=True)
        return 1 - p[:, bc].sum(1)

    base = {m: pm(n, S) for m, n in nets.items()}
    mask = R.m_mask_torch(torch.from_numpy(S.copy()), layout).numpy().reshape(len(S), 5, 320) > 0
    frac_m = mask.mean((0, 1))
    res = {"run": a.run, "seed": a.seed, "n_mal": int((~sb).sum()), "n_ben": int(sb.sum()), "frac_M": frac_m.tolist()}
    for m, net in nets.items():
        dm, db, flip = np.zeros(320), np.zeros(320), np.zeros(320)
        for o in range(320):
            Z = S.copy()
            Z[:, :, o] = 0
            p = pm(net, Z)
            d = np.abs(p - base[m])
            dm[o], db[o] = d[~sb].mean(), d[sb].mean()
            flip[o] = ((p >= 0.5) != (base[m] >= 0.5)).mean()
        pk = []
        for j in range(5):
            Z = S.copy()
            Z[:, j, :] = 0
            pk.append(float(np.abs(pm(net, Z) - base[m]).mean()))
        tot = dm.sum() + 1e-12
        res[m] = {"delta_malware": dm.tolist(), "delta_benign": db.tolist(), "flip": flip.tolist(), "per_packet": pk,
                  "mass_header_0_79": float(dm[:80].sum() / tot), "mass_payload": float(dm[80:].sum() / tot),
                  "mass_in_M": float((dm * frac_m).sum() / tot),
                  "top_offsets": [int(i) for i in np.argsort(-dm)[:15]]}
        print(a.run, m, {kk: res[m][kk] for kk in ("mass_header_0_79", "mass_payload", "mass_in_M", "top_offsets")}, flush=True)
    res["seconds"] = round(time.time() - t0)
    (R.OUT / "results" / f"q_occl_{a.run}_s{a.seed}.json").write_text(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
