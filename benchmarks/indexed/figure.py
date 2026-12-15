"""Paired medians and observed ranges. No fitted curves or confidence approximations."""
import csv
from pathlib import Path
from statistics import median
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main(root):
    with (root/"summary.csv").open() as f:
        summary = list(csv.DictReader(f))
    with (root/"paired.csv").open() as f:
        paired = list(csv.DictReader(f))
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":7,"pdf.fonttype":42,
                         "axes.spines.top":False,"axes.spines.right":False,"axes.linewidth":.6,
                         "xtick.major.size":2.4,"ytick.major.size":2.4})
    fig,axes = plt.subplots(1,3,figsize=(7.15,2.42))
    ns = ["32","64","128","256","512"]
    for ax,label in zip(axes,["a   Prefix time saved (%)","b   Encoder time saved (%)","c   ALBERT failures (%)"]):
        ax.set_title(label,loc="left",size=8,weight="bold",pad=7)
        ax.set_xticks(range(5),ns)
        ax.set_xlabel("Tokens per request",labelpad=3)
        ax.grid(axis="y",color="#e0e5e9",linewidth=.6)
        ax.set_axisbelow(True)
        ax.set_xlim(-.28,4.28)
    for tag,label,color,m,shift in [("tiny","BERT Tiny","#2165a0","o",-.055),
                                    ("mini","MiniLM","#b64923","s",.055)]:
        for j in (0,1):
            med,lo,hi = [],[],[]
            for n in ns:
                if j==0:
                    r, = [s for s in summary if s["tag"]==tag and s["method"]=="full" and s["n"]==n]
                    x,l,h = [float(r[k])*100 for k in ("prefix_gain","prefix_min","prefix_max")]
                else:
                    values = [100*float(r["gain"]) for r in paired if r["tag"]==tag and r["n"]==n and r["method"]=="full"]
                    x,l,h = median(values),min(values),max(values)
                med.append(x)
                lo.append(x-l)
                hi.append(h-x)
            axes[j].errorbar([i+shift for i in range(5)],med,yerr=[lo,hi],marker=m,ms=3.2,
                             color=color,lw=1,elinewidth=.8,capsize=1.6,label=label)
    axes[0].axhline(0,color="#757c80",lw=.6)
    axes[0].legend(frameon=False,loc="lower left",bbox_to_anchor=(.02,.11),fontsize=6.5,borderaxespad=.1)
    for method,label,col,offset in [("compose","Composed","#92a5ad",-.175),
                                    ("full","Tables","#176a65",.175)]:
        points = []
        for n in ns:
            r, = [r for r in summary if r["tag"]=="albert" and r["n"]==n and r["method"]==method]
            points.append(100*int(r["bad_end"])/int(r["n_end"]))
        axes[2].bar([i+offset for i in range(5)],points,.33,label=label,color=col)
    axes[2].legend(frameon=False,loc="upper left",fontsize=6.5,borderaxespad=.1)
    axes[2].set_ylim(0,100)
    axes[1].set_ylim(0,2.8)
    fig.subplots_adjust(left=.056,bottom=.20,right=.99,top=.87,wspace=.28)
    fig.savefig(root/"indexed.pdf",metadata={"CreationDate":None})


if __name__=="__main__":
    main(Path(sys.argv[1]))
