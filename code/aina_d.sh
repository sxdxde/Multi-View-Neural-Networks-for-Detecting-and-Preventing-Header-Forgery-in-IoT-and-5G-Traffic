export CUDA_VISIBLE_DEVICES=1 CNS_FTAG=ceh
for r in ciciot2022 iot23 nidd tii_ssrc23 mcfp 5gad2022; do python code/bi/q_blindatk.py --run $r --seed 6; done
