export CUDA_VISIBLE_DEVICES=1
for s in 6 7 8; do for r in ciciot2022 iot23 nidd tii_ssrc23 mcfp mcfp_strict 5gad2022 ustc; do
 python code/bi/q_blindatk.py --run $r --seed $s
done; done
for r in iot23 nidd 5gad2022 mcfp ciciot2022 tii_ssrc23 mcfp_strict ustc; do
 python code/bi/q_occl.py --run $r --seed 6
done
