for r in 5gad2022 ciciot2022 iot23 mcfp mcfp_strict nidd tii_ssrc23 pfcp5gc sage5g_pfcp ustc; do for s in 6 7 8; do
 python code/bi/q_adapt.py --run $r --seed $s; python code/bi/q_comp.py --run $r --seed $s; done; done
