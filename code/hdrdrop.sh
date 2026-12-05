export CUDA_VISIBLE_DEVICES=1
export CNS_MASK=hdr
for r in iot23 nidd tii_ssrc23 mcfp 5gad2022 ustc ciciot2022 mcfp_strict pfcp5gc sage5g_pfcp; do for s in 6 7 8; do
 python code/bi/run.py --run $r --model mobilenetv2 --loss mask --split random --seed $s --name ${r}_random_mobilenetv2_hdr_s$s
done; done
