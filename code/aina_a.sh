export CUDA_VISIBLE_DEVICES=1
for s in 6 7 8; do python code/bi/q_replay_gad.py --seed $s; done
