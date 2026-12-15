"""Plot only measured, eligible comparisons. LLM panels describe the unmodified runtime."""
from pathlib import Path
import csv
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def read(p):
    with p.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def figure(root):
    level=read(root/"kernelbench"/"level2.csv")
    bench=read(root/"qwen"/"benchmark.csv")
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":7,"pdf.fonttype":42,
                         "axes.spines.top":False,"axes.spines.right":False,"axes.linewidth":.65,
                         "xtick.major.size":2.4,"ytick.major.size":2.4})
    fig,axes=plt.subplots(1,3,figsize=(7.16,2.32),gridspec_kw={"width_ratios":[1.3,1,1]})
    for ax,name in zip(axes,("a   KernelBench L2","b   Qwen3-4B prefill","c   Qwen3-4B decode")):
        ax.set_title(name,loc="left",fontsize=8,weight="bold",pad=7)
        ax.set_axisbelow(True)
        ax.grid(axis="y",lw=.6,color="#dde4ea")
    navy,red="#215d8b","#b84725"
    valid=[r for r in level if r["status"]=="ok" and r["validated_ratio"]]
    main=sorted(float(r["validated_ratio"]) for r in valid if r["backend"]=="accelerate")
    other=[r for r in valid if r["backend"]=="contract"]
    assert len(other)==1
    ax=axes[0]
    ax.axhline(1,ls="--",c="#57616d",lw=.7)
    ax.scatter(range(1,len(main)+1),main,c=[navy if y>1 else red for y in main],s=10,linewidth=0)
    ax.set_xlabel("Validated library cases, ranked")
    ax.set_xlim(0,len(main)+1)
    ax.set_xticks([1,8,16,24,32])
    ax.set_ylim(.985,1.128)
    ax.set_ylabel("Forward speedup (×)")
    ax.text(.04,.95,"Separate reduction case\n#%s   %.2f×"%(other[0]["id"],float(other[0]["validated_ratio"])),
            fontsize=6.5,va="top",transform=ax.transAxes)
    for ax,phase in zip(axes[1:],("pp","tg")):
        xs=[0,1]
        for t,dx,color in [(1,-.19,"#9db3c5"),(4,.19,navy)]:
            heights=[float(next(row["tokens_per_second"] for row in bench
                        if int(row["n"])==n and int(row["threads"])==t and row["phase"]==phase))
                        for n in (128,512)]
            bars=ax.bar([x+dx for x in xs],heights,width=.35,color=color,
                        label="1 thread" if t==1 else "4 threads")
            for b,y in zip(bars,heights):
                ax.annotate("%.1f"%y,(b.get_x()+b.get_width()/2,y),xytext=(0,2),textcoords="offset points",
                            fontsize=6.3,ha="center")
        ax.set_ylim(0,ax.get_ylim()[1]*1.30)
        ax.set_xlim(-.55,1.55)
        ax.set_xticks(xs,["128","512"])
        ax.set_xlabel("Prompt tokens" if phase=="pp" else "Cached tokens")
        ax.set_ylabel("Tokens / s",labelpad=1.8)
        ax.legend(frameon=False,loc="upper center",fontsize=6.2,ncol=2,columnspacing=.8,handlelength=1.1)
    fig.subplots_adjust(left=.077,bottom=.2,right=.985,top=.866,wspace=.47)
    fig.savefig(root/"platforms.pdf",metadata={"CreationDate":None})


if __name__=="__main__":
    figure(Path(sys.argv[1]))
