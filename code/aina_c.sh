export CUDA_VISIBLE_DEVICES=1
export CNS_AUGHDR=1
for r in ciciot2022 iot23 nidd 5gad2022 mcfp tii_ssrc23; do
 python code/bi/run.py --run $r --model mobilenetv2 --loss ce --split random --seed 6 --name ${r}_random_mobilenetv2_ceh_s6
done
