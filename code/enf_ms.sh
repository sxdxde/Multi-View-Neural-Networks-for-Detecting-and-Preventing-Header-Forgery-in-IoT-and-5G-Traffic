export CUDA_VISIBLE_DEVICES=1
for s in 7 8; do
 for r in iot23 nidd tii_ssrc23 mcfp mcfp_strict 5gad2022 ciciot2022 ustc pfcp5gc sage5g_pfcp; do
  python code/bi/q_enf.py --run $r --seed $s
 done
 python code/bi/q_replay.py --seed $s
done
