"""Render the two tables and the consumer ablation from verified CSV files."""
import csv
from pathlib import Path
import sys

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt

mpl.rcParams.update({"font.size":8,"font.family":"DejaVu Sans","pdf.fonttype":42,
                     "axes.linewidth":0.55,"xtick.major.width":0.55,"ytick.major.width":0.55,
                     "svg.hashsalt":"folda-paper","svg.fonttype":"path"})
META = {"CreationDate":None,"ModDate":None}


def data(root,name):
    with (root/"data"/(name+".csv")).open(encoding="utf8") as f:
        return list(csv.DictReader(f))


def chart(ax,rows):
    xs = list(range(len(rows)))
    for name,prefix,label,color,dx in (("independent","i","Independent","#86B4D5",-0.18),
                                       ("folda","f","FOLDA","#E99C75",0.18)):
        y = [float(r[name+"_us"]) for r in rows]
        err = [[abs(float(r[prefix+"_"+s])-v) for r,v in zip(rows,y)] for s in ("min","max")]
        ax.bar([x+dx for x in xs],y,width=.34,color=color,edgecolor=".25",linewidth=.4,
               label=label,yerr=err,error_kw={"ecolor":".15","elinewidth":.65,
                                               "capsize":2,"capthick":.65})
    ax.set_xticks(xs,[r["readers"] for r in rows])
    ax.set_xlim(-.62,len(rows)-.38)
    ax.set_ylim(0,154)
    ax.set_yticks([0,30,60,90,120,150])
    ax.tick_params(length=2,pad=2)
    ax.set_xlabel("Number of consumers",labelpad=2)
    ax.set_ylabel("Latency (µs)",labelpad=2)
    ax.legend(ncol=2,loc="lower center",bbox_to_anchor=(.5,1.0),frameon=False,
              handlelength=1.5,columnspacing=1.3,handletextpad=.45,borderaxespad=0)


def rule_table(ax,heading,positions,body,emphasis):
    ax.set_axis_off()
    n = len(body)
    ax.set_xlim(0,1)
    ax.set_ylim(0,n+1)
    for y,lw in [(n+1,.85),(n,.45),(0,.85)]:
        ax.plot([0,1],[y,y],color="black",lw=lw,clip_on=False)
    for i,items in enumerate([heading]+body):
        for j,(x,s) in enumerate(zip(positions,items)):
            ax.text(x,n+.5-i,s,va="center",ha="left" if j==0 else "right",fontsize=8,
                    fontweight="bold" if i and j==emphasis else "normal")


def main(root):
    rows = data(root,"ablation")
    fig = plt.figure(figsize=(3.35,1.95))
    chart(fig.add_axes([.145,.215,.83,.65]),rows)
    fig.savefig(root/"ablation.pdf",metadata=META)
    fig.savefig(root/"ablation.svg",metadata={"Date":None})
    svg = root/"ablation.svg"
    lines = svg.read_text(encoding="utf8").splitlines()
    svg.write_bytes(("\n".join(line.rstrip() for line in lines)+"\n").encode("utf8"))
    plt.close(fig)

    fig = plt.figure(figsize=(6.85,4.68))
    def text(x,y,s,**kw):
        fig.text(x,y,s,va="top",**kw)
    text(.023,.978,"Table 1.  Multi-consumer projections on Apple M4 (µs)",weight="bold",fontsize=9)
    table = []
    for r in data(root,"performance"):
        table.append([r["case"].capitalize(),r["m"]+" × "+r["k"],r["readers"]+" / "+r["rank"],
                      *(f"{float(r[p+'_us']):.2f}" for p in ("torch","inductor","independent","folda")),
                      f"{float(r['gain']):.2f}×"])
    rule_table(fig.add_axes([.024,.583,.95,.345]),
               ["Case","Input","q / r","PyTorch","TorchInductor","Independent","FOLDA","Speedup"],
               [.008,.244,.329,.45,.618,.765,.875,.992],table,6)
    text(.024,.563,"q consumers, r independent directions. Speedup is relative to Independent.",fontsize=7.6)
    text(.024,.49,"Fig. 1.  Sharing two directions",weight="bold",fontsize=9)
    chart(fig.add_axes([.088,.119,.385,.295]),rows)
    text(.023,.036,"Bars show medians. Whiskers span five seeds.",fontsize=7.2)
    text(.536,.49,"Table 2.  Qwen3-4B attention (µs)",weight="bold",fontsize=9)
    table = [[r["tokens"],f"{float(r['inductor_us']):.2f}",f"{float(r['folda_us']):.2f}",
              f"{float(r['gain']):.2f}×"] for r in data(root,"attention")]
    rule_table(fig.add_axes([.537,.273,.437,.158]),["Tokens","TorchInductor","FOLDA","Speedup"],
               [.01,.535,.755,.99],table,2)
    text(.537,.246,"One causal KV group from layer 0, four query\nheads, head dimension 128. The native SME\npath includes packing and output copy.",fontsize=7.7,linespacing=1.35)
    text(.537,.115,"Steady-state forward latency. Each result is\nthe median of five process medians, with\n25 timed calls per process.",fontsize=7.7,linespacing=1.35)
    fig.savefig(root/"evaluation.pdf",metadata=META)
    plt.close(fig)


if __name__=="__main__":
    main(Path(sys.argv[1]))
