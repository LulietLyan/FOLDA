#!/usr/bin/env python3
"""Paper figure: fusion subgraph latency under additive and composed prices."""
from __future__ import annotations

import csv
import json
from pathlib import Path
from statistics import median

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "results" / "native" / "fusion-price.jsonl"
OUT = ROOT / "results" / "native"

LABELS = {
    "residual-80-640": "80×640",
    "residual-193-1025": "193×1025",
    "residual-256-2048": "256×2048",
    "residual-384-3072": "384×3072",
    "residual-144-1536": "144×1536",
    "qheads-128-r4": "Q heads 128, r=4",
    "qheads-128-full": "Q heads 128, full",
    "qheads-512-r2": "Q heads 512, r=2",
    "swiglu-128-r1": "SwiGLU 128, r=1",
}

mpl.rcParams.update({
    "font.family": "Times New Roman",
    "font.size": 8,
    "axes.labelsize": 8,
    "axes.titlesize": 9,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
    "axes.spines.right": False,
    "axes.spines.top": False,
    "axes.linewidth": 0.6,
    "legend.frameon": False,
})


def load(path: Path):
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    return [row for row in rows if "median_ns" in row]


def grouped(rows):
    names, buckets = [], {}
    for row in rows:
        buckets.setdefault(row["name"], []).append(row)
        if row["name"] not in names:
            names.append(row["name"])
    return names, buckets


def ratios(group, num, den):
    return [item["median_ns"][num] / item["median_ns"][den] for item in group]


def main():
    names, buckets = grouped(load(DATA))
    y = np.arange(len(names))
    fig, (left, right) = plt.subplots(1, 2, figsize=(7.2, 3.55), sharey=True)
    fig.subplots_adjust(left=0.20, right=0.98, bottom=0.15, top=0.78, wspace=0.12)

    left.axvline(1, ls="--", lw=0.7, color="0.3")
    same_plan, add_med = [], []
    for i, name in enumerate(names):
        group = buckets[name]
        vals = ratios(group, "additive", "composed")
        same = all(item["same_plan"] for item in group)
        same_plan.append(same)
        add_med.append(median(vals))
        left.plot([min(vals), max(vals)], [i, i], color="#173b63", lw=1.1)
        left.plot(median(vals), i, marker="o", ms=4.4, color="#173b63",
                  mfc="white" if same else "#173b63", mew=0.8)
    left.set_yticks(y, [LABELS[name] for name in names])
    left.set_xlabel("Additive / composed")
    left.set_title("(a) Price change")
    left.set_xlim(0.97, 1.06)
    left.invert_yaxis()

    series = (
        ("torch", "PyTorch", "#b9b4aa", 0.22),
        ("inductor", "TorchInductor", "#5c7896", 0.0),
        ("independent", "FOLDA independent", "#173b63", -0.22),
    )
    right.axvline(1, ls="--", lw=0.7, color="0.3")
    stored = {key: [] for key, _, _, _ in series}
    for i, name in enumerate(names):
        group = buckets[name]
        for key, _, color, offset in series:
            vals = ratios(group, key, "composed")
            stored[key].append(median(vals))
            right.plot([min(vals), max(vals)], [i + offset, i + offset],
                       color=color, lw=1.0)
            right.plot(median(vals), i + offset, marker="o", ms=3.6,
                       color=color, mew=0.6)
    right.set_xlabel("Baseline / composed")
    right.set_title("(b) Complete forward")
    handles = [plt.Line2D([0], [0], marker="o", color=color, lw=1.0, ms=3.6,
                          label=label)
               for _, label, color, _ in series]
    fig.legend(handles=handles, loc="upper center", ncol=3, fontsize=7.5,
               bbox_to_anchor=(0.59, 0.98))
    xmax = max(max(v) for v in stored.values())
    right.set_xlim(0.75, max(2.5, xmax + 0.08))

    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png", "svg"):
        fig.savefig(OUT / f"fusion-price.{ext}", dpi=300)
    with (OUT / "fusion-price.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["name", "same_plan", "additive_over_composed",
                         "torch_over_composed", "inductor_over_composed",
                         "independent_over_composed"])
        for i, name in enumerate(names):
            writer.writerow([name, int(same_plan[i]), add_med[i],
                             stored["torch"][i], stored["inductor"][i],
                             stored["independent"][i]])
    print("wrote", OUT / "fusion-price.pdf")


if __name__ == "__main__":
    main()
