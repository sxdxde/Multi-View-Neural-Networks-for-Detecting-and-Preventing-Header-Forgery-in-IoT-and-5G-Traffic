for r in ustc sage5g_pfcp pfcp5gc tii_ssrc23 nidd; do for s in 6 7 8; do
 [ -f results/q_adapt_${r}_s$s.json ] || python code/bi/q_adapt.py --run $r --seed $s
 [ -f results/q_comp_${r}_s$s.json ] || python code/bi/q_comp.py --run $r --seed $s
done; done
