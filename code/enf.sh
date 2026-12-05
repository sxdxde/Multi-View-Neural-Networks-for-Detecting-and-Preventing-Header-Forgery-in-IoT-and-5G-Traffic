export CUDA_VISIBLE_DEVICES=1
for r in iot23 nidd tii_ssrc23 mcfp mcfp_strict 5gad2022 ciciot2022 ustc pfcp5gc sage5g_pfcp; do
 python code/bi/q_enf.py --run $r --seed 6
done
