"""False-alarm diagnosis for BAG (descriptive; no method is selected on these numbers).

One run x seed x member family (as x_ext.py) -> results/fa_<run>_s<seed>_<members>.json:
  * attribution of each BAG false alarm (benign test flow not cleared) to the members that convict it:
    F-only ("free": removable without touching the blind bound) vs any blind member B/C ("bound-locked")
  * label conflicts: benign test flows whose full image / blind image (M zeroed) / C features are identical to
    a malware training flow (no model that sees only that input can clear them without missing that malware)
  * host concentration of false alarms (meta 'src'), and per-host false-alarm rate vs training flows of that host
  * margins: each convicting member's P(benign) on the false alarms
  * the malware classes false alarms are assigned to
  * descriptive operating curve on test: add the same bias to each member's benign log-probability and record BAG
    benign recall / attack recall and B's miss rate (the bound). Test-set only, therefore NOT used for any choice.

  python code/bi/fa_diag.py --run tii_ssrc23 --seed 3 --members base
"""
import argparse
import hashlib
import json
import time
from collections import Counter

import numpy as np

import x_ext as X
from x_ext import E5, R, T, L


def hashes(A):
    A = np.ascontiguousarray(A.reshape(len(A), -1))
    return np.array([hashlib.blake2b(r.tobytes(), digest_size=12).hexdigest() for r in A])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--members", default="base", choices=["cns29", "base", "gate"])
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
    fF, fB, old = X.members(a.run, a.seed, a.members)
    F = E5.load_net(fF, k, layout, False, old)
    B = E5.load_net(fB, k, layout, True, old)
    lf = T.logits_of(F, X3[te], 2048)
    lb = T.logits_of(B, X3[te], 2048)
    import xgboost as xgb
    cm = xgb.XGBClassifier(n_estimators=200, max_depth=6, learning_rate=0.1, tree_method="hist", random_state=a.seed,
                           n_jobs=16)
    cfe = E5.c_features(X3, layout)
    cm.fit(cfe[tr], y[tr], sample_weight=L.class_weights(y[tr], k)[y[tr]])
    lc = np.log(np.maximum(cm.predict_proba(cfe[te]), 1e-9))

    def logp(z):
        z = z - z.max(1, keepdims=True)
        return z - np.log(np.exp(z).sum(1, keepdims=True))
    lpf, lpb, lpc = logp(lf), logp(lb), logp(lc)
    yte = y[te]
    yb = bc[yte]
    ben = np.flatnonzero(yb)
    cf, cb, cc = ~bc[lf.argmax(1)], ~bc[lb.argmax(1)], ~bc[lc.argmax(1)]  # convicts
    fa = (cf | cb | cc) & yb
    res = {"run": a.run, "seed": a.seed, "members": a.members, "n_benign_test": int(yb.sum()),
           "n_false_alarms": int(fa.sum()), "BAG_benign_recall": 100 * (1 - fa.sum() / max(yb.sum(), 1))}
    # attribution
    combo = Counter()
    for i in np.flatnonzero(fa):
        combo["".join(n for n, c in (("F", cf[i]), ("B", cb[i]), ("C", cc[i])) if c)] += 1
    res["attribution"] = dict(combo)
    res["F_only_share"] = 100 * combo.get("F", 0) / max(fa.sum(), 1)
    res["bound_locked_share"] = 100 * ((cb | cc) & fa).sum() / max(fa.sum(), 1)
    res["member_fpr"] = {n: 100 * (c & yb).sum() / max(yb.sum(), 1) for n, c in (("F", cf), ("B", cb), ("C", cc))}
    # label conflicts with malware training flows
    mal_tr = tr[~bc[y[tr]]]
    blind = R.zero_m_np(X3, layout).reshape(len(X3), 5, 320)
    conf = {}
    for tag, rep in (("full", X3), ("blind", blind), ("cfeat", cfe)):
        hm = set(hashes(rep[mal_tr]))
        ht = hashes(rep[te[ben]])
        hit = np.isin(ht, list(hm))
        fa_b = fa[ben]
        conf[tag] = {"benign_test_conflicting_pct": 100 * float(hit.mean()),
                     "false_alarms_conflicting_pct": 100 * float(hit[fa_b].mean()) if fa_b.any() else 0.0}
    res["label_conflicts"] = conf
    # host concentration
    src = meta["src"].astype(str).to_numpy()
    s_te = src[te]
    fa_hosts = Counter(s_te[fa])
    tot = sum(fa_hosts.values())
    top = fa_hosts.most_common()
    cum, n80 = 0, 0
    for _, c in top:
        cum += c
        n80 += 1
        if cum >= 0.8 * tot:
            break
    tr_ben_hosts = Counter(src[tr][bc[y[tr]]])
    te_ben_hosts = Counter(s_te[yb])
    res["hosts"] = {"n_benign_hosts_test": len(te_ben_hosts), "n_hosts_with_fa": len(fa_hosts),
                    "hosts_for_80pct_fa": n80, "top_host_fa_share": 100 * top[0][1] / tot if tot else 0.0,
                    "per_host": [{"fa": int(c), "test_benign": int(te_ben_hosts[h]), "train_benign": int(tr_ben_hosts.get(h, 0)),
                                  "rate": 100 * c / te_ben_hosts[h]} for h, c in top[:10]]}
    # margins on false alarms (P(benign) of each convicting member)
    marg = {}
    for n, lp, c in (("F", lpf, cf), ("B", lpb, cb), ("C", lpc, cc)):
        sel = fa & c
        if sel.any():
            pb_ = np.exp(lp[sel][:, bc]).sum(1)
            marg[n] = {"n": int(sel.sum()), "median_p_benign": float(np.median(pb_)),
                       "pct_p_benign_gt_0.2": 100 * float((pb_ > 0.2).mean()),
                       "pct_p_benign_lt_0.01": 100 * float((pb_ < 0.01).mean())}
    res["margins"] = marg
    # assigned malware class of false alarms (by the first convicting member F > B > C)
    assigned = np.where(cf, lf.argmax(1), np.where(cb, lb.argmax(1), lc.argmax(1)))
    res["fa_assigned_class"] = {classes[c]: int(n) for c, n in Counter(assigned[fa]).most_common()}
    # descriptive operating curve (test only; not used for selection)
    curve = []
    for beta in (0, 0.5, 1, 2, 3, 4, 6):
        def clears(lp):
            z = lp.copy()
            z[:, bc] += beta
            return bc[z.argmax(1)]
        kf, kb, kc = clears(lpf), clears(lpb), clears(lpc)
        cl = kf & kb & kc
        curve.append({"beta": beta, "BAG_benign_recall": 100 * float(cl[yb].mean()),
                      "BAG_attack_recall": 100 * float((~cl[~yb]).mean()),
                      "B_miss": 100 * float(kb[~yb].mean()), "blind_miss": 100 * float((kb & kc)[~yb].mean()),
                      "BAG_benign_recall_F_only_bias": 100 * float((clears(lpf) & bc[lpb.argmax(1)] & bc[lpc.argmax(1)])[yb].mean()),
                      "BAG_attack_recall_F_only_bias": 100 * float((~(clears(lpf) & bc[lpb.argmax(1)] & bc[lpc.argmax(1)]))[~yb].mean())})
    res["curve_test_descriptive"] = curve
    res["seconds"] = round(time.time() - t0)
    out = R.OUT / "results" / f"fa_{a.run}_s{a.seed}_{a.members}.json"
    out.write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps({k_: res[k_] for k_ in ("run", "seed", "BAG_benign_recall", "attribution", "F_only_share",
                                               "bound_locked_share", "label_conflicts")}, default=float))


if __name__ == "__main__":
    main()
