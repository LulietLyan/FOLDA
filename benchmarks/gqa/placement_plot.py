"""Plot both controls and the declared policy in input-size order."""
import csv
from pathlib import Path
import sys
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

root = Path(sys.argv[1])
groups = {}
for row in csv.DictReader((root/'summary.csv').open()):
    groups.setdefault((row['tokens'],row['window']),{})[row['method']]=row
x = np.arange(len(groups))
mpl.rcParams.update({"font.size":8,"pdf.fonttype":42,"axes.spines.top":False,
                     "axes.spines.right":False,"axes.linewidth":.6,"axes.labelsize":8})
fig,ax = plt.subplots(1,2,figsize=(7.15,2.52))
for a in ax:
    a.set_axisbelow(True)
    a.grid(axis="y",color=".89",linewidth=.45)
    a.set_xticks(x,[t+("w" if w!="0" else "") for t,w in groups],rotation=35,ha="right")
    a.set_xlabel("Query tokens  (w = windowed)")
for i,(name,lab,color) in enumerate([('cap','Strip only','#3d7798'),('early','Submit early','#d3893e'),
                                     ('stream','Both','#29775b')]):
    y = [float(row[name]['vs_whole']) for row in groups.values()]
    ax[0].plot(x,y,marker=['s','^','o'][i],color=color,label=lab,ms=3.8,lw=1)
ax[0].axhline(1,ls="--",c=".2",lw=.7)
ax[0].set_ylabel("Speedup over whole tile (×)")
ax[0].set_ylim(top=ax[0].get_ylim()[1]+.14)
ax[0].legend(loc="upper left",frameon=False,ncol=3,fontsize=7.1,handlelength=1.1,
             handletextpad=.25,borderaxespad=.1,columnspacing=.6)
for i,(name,lab,color) in enumerate([('whole','Whole tile','#8c9bab'),('stream','Bounded strip','#29775b')]):
    y = [float(row[name]['transpose_bytes'])/2**20 for row in groups.values()]
    ax[1].bar(x+(i-.5)*.39,y,width=.37,color=color,label=lab)
ax[1].set_ylabel("Transpose scratch (MiB)")
ax[1].set_ylim(top=ax[1].get_ylim()[1]*1.21)
ax[1].legend(frameon=False,ncol=2,fontsize=7.1,loc="upper left",handlelength=1.2)
fig.tight_layout(pad=.3,w_pad=.85)
fig.savefig(root/"placement.pdf")
