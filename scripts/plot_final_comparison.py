#!/usr/bin/env python3
"""Plot verified three-seed confirmations and matched pilot tradeoffs."""
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

OUT = Path("deliverables/figures")
OUT.mkdir(parents=True, exist_ok=True)
CONFIRMED = {
 "Hierarchical":{"linear":[.2393,.2141,.2527],"knn":[.4781,.5141,.5112],"prediction":[.0221167,.0252167,.0200240],"rankme":[2.7426,2.9730,2.8682],"condition":[28455.4,30897.5,32613.6]},
 "VICReg":{"linear":[.3625,.3762,.3732],"knn":[.3685,.4067,.3840],"prediction":[.104187,.091983,.080548],"rankme":[13.7680,16.5265,15.8227],"condition":[999.49,755.89,806.86]},
 "Site-VICReg":{"linear":[.2226,.2553,.2206],"knn":[.2539,.2723,.2259],"prediction":[.924580,1.018026,.930285],"rankme":[48.0595,47.6590,46.0542],"condition":[176.34,169.11,175.27]},
}
PILOTS = {
 "Prediction-only":(.3317,.4559,"baseline"),"VICReg":(.3063,.3314,"baseline"),"Legacy SIGReg":(.3091,.4591,"baseline"),"Corrected SIGReg":(.3207,.4620,"baseline"),
 "Hierarchical":(.2283,.5063,"hierarchical"),"Dynamic only":(.2791,.4630,"ablation"),"Local only":(.3249,.4594,"ablation"),"Local + dynamic":(.2427,.4728,"ablation"),
 "Dual concat":(.3167,.3397,"architecture"),"Trajectory correct concat":(.3237,.4578,"architecture"),"Site-VICReg 1.0":(.2404,.2967,"site"),"Site sim=10":(.3517,.3557,"balance"),"Site sim=20":(.2921,.3863,"balance"),
}

def save(fig, stem):
 fig.tight_layout()
 for suffix in ("png","svg"): fig.savefig(OUT/f"{stem}.{suffix}",dpi=240,bbox_inches="tight")
 plt.close(fig)

def confirmed_tradeoff():
 fig,axes=plt.subplots(1,3,figsize=(11.2,3.7)); colors=["#4c78a8","#f58518","#54a24b"]
 for axis,(key,title) in zip(axes,[("linear","Linear-probe MSE"),("knn","kNN MSE"),("prediction","JEPA prediction MSE")]):
  for i,(name,values) in enumerate(CONFIRMED.items()):
   data=np.asarray(values[key]); axis.errorbar(i,data.mean(),yerr=data.std(ddof=1),fmt="o",color=colors[i],capsize=4,markersize=7); axis.scatter(np.full(3,i)+[-.08,0,.08],data,color=colors[i],alpha=.5,s=20)
  axis.set_xticks(range(3),CONFIRMED,rotation=25,ha="right"); axis.set_title(title); axis.set_ylabel("Validation MSE (lower is better)"); axis.spines[["top","right"]].set_visible(False)
  if key=="prediction": axis.set_yscale("log")
 save(fig,"confirmed_tradeoff")

def confirmed_geometry():
 fig,axes=plt.subplots(1,2,figsize=(7.8,3.6)); colors=["#4c78a8","#f58518","#54a24b"]
 for axis,key,title,log in [(axes[0],"rankme","Effective rank (RankMe)",False),(axes[1],"condition","Stable condition number",True)]:
  for i,values in enumerate(CONFIRMED.values()):
   data=np.asarray(values[key]); axis.bar(i,data.mean(),color=colors[i]); axis.errorbar(i,data.mean(),yerr=data.std(ddof=1),fmt="none",color="black",capsize=4)
  axis.set_xticks(range(3),CONFIRMED,rotation=25,ha="right"); axis.set_title(title); axis.spines[["top","right"]].set_visible(False)
  if log: axis.set_yscale("log")
 save(fig,"confirmed_geometry")

def pilot_landscape():
 palette={"baseline":"#7f7f7f","hierarchical":"#4c78a8","ablation":"#72b7b2","architecture":"#b279a2","site":"#54a24b","balance":"#e45756"}
 fig,axis=plt.subplots(figsize=(8,6))
 for name,(linear,knn,family) in PILOTS.items(): axis.scatter(linear,knn,color=palette[family],s=55); axis.annotate(name,(linear,knn),xytext=(5,4),textcoords="offset points",fontsize=7.5)
 axis.set(xlabel="Validation linear mean MSE (lower is better)",ylabel="Validation kNN mean MSE (lower is better)",title="Matched 160-update pilot landscape"); axis.spines[["top","right"]].set_visible(False); save(fig,"pilot_tradeoff_landscape")

if __name__=="__main__":
 confirmed_tradeoff(); confirmed_geometry(); pilot_landscape(); print(f"Wrote final comparison figures to {OUT}")
