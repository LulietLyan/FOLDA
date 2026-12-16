"""Paired measurements and estimated one-use costs for the five DAGs."""
import csv
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FormatStrFormatter

ROOT = Path(__file__).resolve().parents[2]
folder = ROOT/"results/native"
with (folder/"graph-confirm.csv").open() as f:
    records = list(csv.DictReader(f))
mpl.rcParams.update({"font.family":"DejaVu Sans","font.size":8,"pdf.fonttype":42,
                     "axes.spines.right":False,"axes.spines.top":False,"axes.linewidth":.6,
                     "xtick.major.width":.6,"ytick.major.size":0,"xtick.major.size":3})
series = [("m4","Apple M4","#195f94","o"),("linux","Kunpeng","#b05113","s")]
fig,(left,right) = plt.subplots(1,2,figsize=(7.05,2.34))
fig.subplots_adjust(left=.156,right=.98,bottom=.197,top=.751,wspace=.18)
for axis,n,metric,title in ((left,"1","cumulative_gain","(a) Preparation + one call"),
                            (right,"10000","paired_gain","(b) Steady state, planned for 10,000 calls")):
    axis.axvline(1,ls="--",lw=.7,color="0.25")
    for j,(tag,_,color,marker) in enumerate(series):
        rows = [r for r in records if r["device"]==tag and r["calls"]==n]
        for i,r in enumerate(rows):
            y = i+(j-.5)*.34
            if n=="10000":
                axis.plot([float(r["min_gain"]),float(r["max_gain"])],[y,y],lw=1.25,color=color)
            hollow = r["same_plan"]=="1"
            axis.plot(float(r[metric]),y,marker=marker,ms=4.2,color=color,
                      mfc="white" if hollow else color,mew=.8)
    axis.set_ylim(4.55,-.55)
    axis.set_yticks(range(5),[f'{r["m"]} × {r["k"]}' if axis is left else "" for r in rows])
    axis.set_title(title,fontsize=8.2,pad=5)
    axis.set_xlabel("Time ratio (Independent / FOLDA)")
    axis.xaxis.set_major_formatter(FormatStrFormatter("%.2f"))
left.set_ylabel("Input rows × columns")
left.set_xlim(.75,1.025)
right.set_xlim(.955,1.23)
fig.legend([Line2D([],[],marker=m,ms=4,color=c,lw=1) for _,_,c,m in series]+
           [Line2D([],[],marker="o",mfc="white",mec="0.3",ms=4,lw=0)],
           ["Apple M4","Kunpeng","Identical plans"],loc="upper center",frameon=False,ncol=3)
fig.savefig(folder/"graph-confirm.pdf",metadata={"CreationDate":None,"ModDate":None})
if (ROOT/"experiments/native").is_dir():
    fig.savefig(ROOT/"experiments/native/graph-confirm.png",dpi=165)
