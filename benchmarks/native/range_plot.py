"""Generate the two-device held-out gap figure from the verified table."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt

DEST = Path(__file__).resolve().parents[2]/"results/native"


def figure():
    with (DEST/"range.csv").open() as f:
        rows = list(csv.DictReader(f))
    plt.rcParams.update({"font.size":8,"pdf.fonttype":42,"axes.linewidth":0.6,
                         "axes.spines.top":False,"axes.spines.right":False})
    fig,ax = plt.subplots(1,2,figsize=(6.95,1.95),sharey=True)
    for axis,device,title in zip(ax,("m4","linux"),("Apple M4","Kunpeng (Linux)")):
        points = [r for r in rows if r["device"]==device]
        for col,label,c,marker,shift in (
                ("sync128_new_width_gap_pct","Uniform 128 rows","#666666","x",-0.2),
                ("model_only_gap_pct","Cost model only","#b05d00","^",0),
                ("gap_pct","Automatic selection","#006895","o",0.2)):
            axis.plot([i+shift for i in range(len(points))],[float(r[col]) for r in points],
                      color=c,marker=marker,linestyle="none",label=label,ms=4,markeredgewidth=.9)
        axis.set_xticks(range(len(points)),[r["n"] for r in points])
        axis.set_title(title,fontsize=9,pad=2)
        axis.tick_params(length=2,pad=2)
        axis.set_ylim(-.38,5.25)
        axis.set_axisbelow(True)
        axis.grid(axis="y",lw=.4,color="#cecece")
        axis.set_xlabel("Prompt length (tokens)",labelpad=1)
    ax[0].set_ylabel("Gap to measured best (%)",labelpad=2)
    fig.legend(*ax[0].get_legend_handles_labels(),loc="upper center",ncol=3,
               frameon=False,handletextpad=.1,columnspacing=1.4,borderaxespad=.1)
    fig.subplots_adjust(left=.067,right=.99,bottom=.2,top=.76,wspace=.1)
    return fig


if __name__=="__main__":
    figure().savefig(DEST/"range-gap.pdf",metadata={"CreationDate":None})
