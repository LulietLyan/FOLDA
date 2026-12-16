"""Rebuild the two-column figure from the verified, paired holdout data."""
import csv
from pathlib import Path
from statistics import geometric_mean

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT/"results/native"
mpl.rcParams.update({"font.family":"DejaVu Sans","font.size":8,"pdf.fonttype":42,
                     "axes.spines.right":False,"axes.spines.top":False,"axes.linewidth":0.6,
                     "xtick.major.width":0.6,"ytick.major.width":0.6,"xtick.major.size":3})
with (OUT/"head-frontier.csv").open() as f:
    rows = [r for r in csv.DictReader(f) if r["trial"]=="edge"]
cases = ["five7","five12","five19","seven9","seven13","seven23"]
labels = ["5 × 7","5 × 12","5 × 19","7 × 9","7 × 13","7 × 23"]
series = [("m4","Apple M4","#17649a","o"),("linux","Kunpeng","#ac4e14","s")]
fig,axes = plt.subplots(1,2,figsize=(7.05,2.42))
fig.subplots_adjust(left=.136,right=.975,top=.755,bottom=.205,wspace=.23)
for col,(ax,metric,title) in enumerate(zip(axes,("compile_gain","forward_gain"),
                                          ("(a) Cold compilation","(b) Full forward pass"))):
    ax.axvline(1,color="0.35",lw=.8,ls="--")
    for i in range(1,len(cases),2):
        ax.axhspan(i-.48,i+.48,color="0.96",zorder=-2)
    for j,(device,_,color,marker) in enumerate(series):
        for i,case in enumerate(cases):
            v = [float(r[metric]) for r in rows if r["case"]==case and r["device"]==device]
            y = i+(j-.5)*.35
            ax.plot([min(v),max(v)],[y,y],lw=1.,color=color)
            ax.plot(geometric_mean(v),y,marker=marker,ms=4,color=color,mec="white",mew=.4)
    ax.set_ylim(5.55,-.55)
    ax.set_yticks(range(6),labels if not col else [""]*6)
    ax.tick_params(axis="y",length=0)
    ax.set_title(title,fontsize=8.5,pad=4)
    ax.set_xlabel("Full search time / pruned search time" if not col else "Forward time ratio (full / pruned)")
    ax.margins(x=.07)
axes[0].set_ylabel("Heads × channels")
fig.legend([Line2D([],[],color=c,marker=m,ms=4,lw=1) for _,_,c,m in series],
           [v[1] for v in series],loc="upper center",ncol=2,frameon=False,handlelength=1.5)
fig.savefig(OUT/"head-cost.pdf",metadata={"CreationDate":None,"ModDate":None})
if (ROOT/"experiments/native").is_dir():
    fig.savefig(ROOT/"experiments/native/head-cost.png",dpi=160)
