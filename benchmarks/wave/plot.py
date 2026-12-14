"""Plot end-to-end ratios. Dots use two-level medians, lines span process ratios."""
import csv
from pathlib import Path
import sys

import matplotlib as mpl
import matplotlib.pyplot as plt

root = Path(sys.argv[1])
with (root/"pairs.csv").open() as f:
    rows = list(csv.DictReader(f))
mpl.rcParams.update({"font.size": 8, "pdf.fonttype": 42, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.linewidth": .6,
                     "ytick.major.size": 0, "xtick.major.size": 3})
fig, panels = plt.subplots(1, 2, figsize=(7.15, 2.62), sharex=True)
series = [("wait", "Immediate wait", "#168166", "o"),
          ("p128", "Fixed 128", "#3564a5", "s"),
          ("acc", "Accelerate", "#c65b25", "^")]
for ax, kind, title in zip(panels, ("rms", "gqa"), ("a   RMSNorm + Q/K/V", "b   Grouped attention")):
    records = [r for r in rows if r["kind"] == kind]
    labels = list(dict.fromkeys(r["shape"] for r in records))
    ax.axvline(1, color=".42", lw=.8, ls="--")
    for i, (base, name, color, marker) in enumerate(series):
        if base == "acc":
            base = "accelerate" if kind == "rms" else "acc128"
        data = [r for r in records if r["baseline"] == base]
        y = [labels.index(r["shape"])+(i-1)*.22 for r in data]
        for y0, r in zip(y, data):
            ax.plot([float(r["worst"]), float(r["best"])], [y0, y0],
                    color=color, lw=.9, alpha=.58, solid_capstyle="round")
        ax.scatter([float(r["ratio"]) for r in data], y, s=13,
                   color=color, marker=marker, label=name, zorder=3)
    ax.set_yticks(range(len(labels)), [s.replace("x", "·") for s in labels], fontsize=7)
    ax.set_ylim(len(labels)-.5, -.5)
    ax.set_title(title, loc="left", fontsize=9, fontweight="bold")
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=".91", lw=.45)
    ax.set_xlabel("Baseline time / planned time")
fig.legend(*panels[0].get_legend_handles_labels(), loc="lower center", ncol=3,
           frameon=False, handletextpad=.25, columnspacing=1.8)
fig.subplots_adjust(left=.145, right=.98, bottom=.28, top=.90, wspace=.74)
fig.savefig(root/"wave.pdf", bbox_inches="tight", pad_inches=.035)
