"""Print one line per finished result JSON (run.py and tier0.py outputs)."""
import glob, json, sys
rows = []
for f in sorted(glob.glob(sys.argv[1] + "/*.json")):
    r = json.load(open(f))
    if r.get("name", "").startswith("tier0"):
        m = r["markov"]
        print(f"{r['name']:45s} markov cov {m['coverage']:.1f} acc {m['acc_resolved']:.2f} fclear {m['false_clear']:.2f} pkts {m['mean_packets_to_decision']:.2f} | tree_d4 cov {r['tree_d4']['coverage']:.1f} | mlp100 cov {r['mlp_100']['coverage']:.1f} | inv {r.get('tier0_input_changed_by_header_attacks')}")
    elif "clean" in r:
        c = r["clean"]
        atk = " ".join(f"{k[7:]}:{v['cond']:.1f}" for k, v in r.items() if k.startswith("attack_"))
        print(f"{r['name']:45s} F1 {c['macro_f1']:.2f} benRec {c['benign_recall']:.1f} | cond {atk} | viol {r.get('blind_identity_violations', '-')} | {r.get('train_seconds')}s")
