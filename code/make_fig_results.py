import json, glob, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
R="remote_mirror/results/"
plt.rcParams.update({"font.family":"sans-serif","font.size":6.5,"axes.spines.top":False,"axes.spines.right":False,"axes.linewidth":.6,"axes.grid":True,"axes.axisbelow":True,"grid.color":"#e6e6e6","grid.linewidth":.5,"pdf.fonttype":42})
RED,GRN,BLU,AMB,GRY="#D62828","#2E9B4A","#1F6FD1","#E08A00","#9aa0a6"
# (a) Table 1, attack b
names=["5GAD","CICIoT","IoT-23","MCFP","MCFP-s","5G-NIDD","TII","PFCP","SAGE"]
Fb=[100,99,70,96,96,91,17,15,45]; Bb=[.04,.03,.05,0,0,.07,0,.95,1.30]
# (b) occlusion
ds=["5gad2022","ciciot2022","iot23","mcfp","mcfp_strict","nidd","tii_ssrc23","ustc"]
lab=["5GAD","CICIoT","IoT-23","MCFP","MCFP-s","5G-NIDD","TII","USTC"]
occ={m:[json.load(open(f"{R}q_occl_{d}_s6.json"))[m] for d in ds] for m in("F","B")}
# (c) site
sd=["IoT-23","MCFP","MCFP-s","TII"]; base=[74.3,35.9,54.3,30.0]; s5=[79.6,55.4,87.6,32.2]; s10=[80.8,57.7,88.6,59.2]; s20=[82.3,68.2,91.3,71.2]
# (d) length edits (seed 6)
dd=["ciciot2022","iot23","tii_ssrc23","mcfp","nidd","5gad2022"]; dl=["CICIoT","IoT-23","TII","MCFP","5G-NIDD","5GAD"]
std=[json.load(open(f"{R}q_blindatk_{d}_s6.json"))["match"] for d in dd]; aug=[json.load(open(f"{R}q_blindatk_aug_{d}_s6.json"))["match"] for d in dd]
fig,ax=plt.subplots(2,2,figsize=(4.8,3.4))
def tag(a,t): a.set_title(t,loc="left",fontsize=6.8,fontweight="bold")
a=ax[0,0];x=np.arange(len(names));w=.38
a.bar(x-w/2,Fb,w,color=RED,label="Full model $F$ (success)");b=a.bar(x+w/2,np.maximum(Bb,.25),w,color=GRN,label="BAG (forged clearance)")
a.set_xticks(x);a.set_xticklabels(names,rotation=40,ha="right");a.set_ylabel("% of detected malware");a.set_ylim(0,135);a.legend(frameon=False,fontsize=5.3,loc="upper right");tag(a,"(a) Header forgery, attack $b$")
a=ax[0,1];y=np.arange(len(ds));h=.36
for k,(m,off) in enumerate((("F",-h/2),("B",h/2))):
    M=np.array([o["mass_in_M"] for o in occ[m]])*100;H=np.array([o["mass_header_0_79"] for o in occ[m]])*100-M;P=np.array([o["mass_payload"] for o in occ[m]])*100
    a.barh(y+off,M,h,color=RED,label="Mutable bytes $M$" if k==0 else None);a.barh(y+off,H,h,left=M,color=AMB,label="Other header" if k==0 else None);a.barh(y+off,P,h,left=M+H,color=GRY,label="Payload" if k==0 else None)
    for yi,mm in zip(y,M): a.text(101.5,yi+off,m,va="center",fontsize=4.6)
a.set_yticks(y);a.set_yticklabels(lab);a.invert_yaxis();a.set_xlim(0,108);a.set_xlabel("% of occlusion mass (top $F$, bottom $B$)");a.legend(frameon=False,fontsize=5.3,loc="lower center",ncol=3,bbox_to_anchor=(.45,-.52));tag(a,"(b) Where the models look")
a=ax[1,0];x=np.arange(4);w=.2
for i,(v,c,l) in enumerate(((base,GRY,"BAG, no adaptation"),(s5,"#f3c27a","+5% site capture"),(s10,"#eda03a","+10%"),(s20,AMB,"+20%"))): a.bar(x+(i-1.5)*w,v,w,color=c,label=l)
a.set_xticks(x);a.set_xticklabels(sd);a.set_ylabel("Benign recall, held-out hosts (%)");a.set_ylim(0,112);a.legend(frameon=False,fontsize=5.3,ncol=2,loc="upper left");tag(a,"(c) Certified site adaptation")
a=ax[1,1];x=np.arange(len(dd));w=.27
a.bar(x-w,[s["F"] for s in std],w,color=RED,label="$F$");a.bar(x,[s["F"] for s in aug],w,color=BLU,label="$F$, header-augmented");a.bar(x+w,[max(s["blind"],.3) for s in std],w,color=GRN,label="Blind pair $B\\wedge C$")
a.set_xticks(x);a.set_xticklabels(dl,rotation=40,ha="right");a.set_ylabel("% of malware cleared");a.set_ylim(0,150);a.legend(frameon=False,fontsize=5.3,ncol=3,loc="upper center",columnspacing=.8,handlelength=1);tag(a,"(d) Length matching (seed 6)")
fig.tight_layout(h_pad=1.8,w_pad=1.5)
fig.savefig("paper_aina/figs/fig_results.pdf");fig.savefig("paper_aina/figs/fig_results.png",dpi=200)
