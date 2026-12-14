"""Paired process ratios for the controlled address experiment."""
import csv
from pathlib import Path
import sys

import matplotlib as mpl
import matplotlib.pyplot as plt

root = Path(sys.argv[1])
data = {}
with (root/"summary.csv").open() as f:
    for r in csv.DictReader(f):
        data.setdefault(r["shape"], {})[r["method"]] = r
mpl.rcParams.update({"font.size": 8, "pdf.fonttype": 42, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.linewidth": .6})
fig, ax = plt.subplots(figsize=(4.6, 1.95))
ax.axvline(0, color=".35", ls="--", lw=.7)
for i, (label, a, b, color) in enumerate([("Three to spaced pair", "three", "gap", "#127963"),
                                         ("Spaced to adjacent pair", "gap", "two", "#ae5526")]):
    for j, row in enumerate(data.values()):
        y = j + (i-.5)*.31
        x0, x1 = (list(map(float, row[n]["process_ms"].split("|"))) for n in (a, b))
        xs = [100*(1-q/p) for p, q in zip(x0, x1)]
        ax.scatter(xs, [y]*len(xs), facecolors="none", edgecolors=color, s=11, lw=.7)
        ax.scatter(100*(1-float(row[b]["ms"])/float(row[a]["ms"])), y, color=color,
                   marker="D", s=17, label=label if not j else None)
ax.set_yticks(range(len(data)), [f"T={s.split('x')[0]}, K={s.split('x')[2]}" for s in data])
ax.set_ylim(len(data)-.5, -.5)
ax.set_xlabel("Forward time reduction (%)")
ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(.36, 1.0),
          handletextpad=.1, columnspacing=.8, ncol=2, fontsize=7.5)
fig.savefig(root/"address.pdf", bbox_inches="tight", pad_inches=.04)
