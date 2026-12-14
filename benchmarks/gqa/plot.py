"""Plot the full verification set and held-out scheduler test."""
import csv
from pathlib import Path
import sys
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

verify,flow,dest = map(Path,sys.argv[1:])
mpl.rcParams.update({"font.size":8,"pdf.fonttype":42,"axes.spines.top":False,
                     "axes.spines.right":False,"axes.linewidth":.6,"axes.labelsize":8})
fig, axes = plt.subplots(1,2,figsize=(7.15,2.32),gridspec_kw=dict(width_ratios=[1.45,1]))


def read(name):
    table = {}
    for row in csv.DictReader((name/"summary.csv").open()):
        key = tuple(int(row[c]) for c in ("tokens","heads","kv","dim","window"))
        table.setdefault(key,{})[row["method"]] = float(row["ms"])
    return table


for ax,folder,ref,methods,caption in [
    (axes[0],verify,"sync3",[("pipe","256 rows"),("half","128 rows")],"a   Overlap vs. sequential SME"),
    (axes[1],flow,"half",[("joint","Area"),("flow","Overlap cost")],"b   Planner vs. 128 rows")]:
    table = read(folder)
    if folder==flow:
        table={k:v for k,v in table.items() if k[0] not in (192,4096)}
    x = np.arange(len(table))
    ax.set_axisbelow(True)
    ax.grid(axis="y",color=".88",linewidth=.45)
    for j,(name,label) in enumerate(methods):
        y = [a[ref]/a[name] for a in table.values()]
        ax.bar(x+(j-.5)*.38,y,width=.36,color=["#346a91","#d3893e"][j],label=label)
    ax.axhline(1,color="black",lw=.7,ls="--")
    ax.set_xticks(x,[str(k[0])+("w" if k[4] else "") for k in table],rotation=30,ha="right")
    ax.set_xlabel("Query tokens  (w = windowed)")
    ax.set_title(caption,loc="left",fontsize=8.6,fontweight="bold",pad=3)
    ax.set_ylim(0,1.96 if folder==verify else 1.54)
    ax.legend(ncol=2,frameon=False,loc="upper left",fontsize=7.3,handlelength=1.2,
              handletextpad=.4,columnspacing=.8,borderaxespad=.15)
axes[0].set_ylabel("Full forward speedup (×)")
fig.tight_layout(pad=.35,w_pad=.9)
fig.savefig(dest)
