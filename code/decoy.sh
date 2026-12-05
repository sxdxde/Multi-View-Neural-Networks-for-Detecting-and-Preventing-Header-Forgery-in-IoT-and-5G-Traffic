export CUDA_VISIBLE_DEVICES=1
export CNS_DECOY=1
for r in iot23 nidd 5gad2022 mcfp tii_ssrc23 ciciot2022 ustc; do
 python code/bi/run.py --run $r --model mobilenetv2 --loss ce --split random --seed 6 --name ${r}_random_mobilenetv2_ced_s6
 python code/bi/run.py --run $r --model mobilenetv2 --loss mask --split random --seed 6 --name ${r}_random_mobilenetv2_maskd_s6
 CNS_DECOY= python code/bi/q_adapt.py --run $r --seed 6 --dec
done
