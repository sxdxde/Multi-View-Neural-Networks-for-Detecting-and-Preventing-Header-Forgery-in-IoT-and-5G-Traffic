export CUDA_VISIBLE_DEVICES=1
for r in ciciot2022 iot23 nidd tii_ssrc23 mcfp 5gad2022 mcfp_strict ustc; do python code/bi/q_fusion.py --run $r --seed 6; done
