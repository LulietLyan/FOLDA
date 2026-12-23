#!/usr/bin/env python3
"""Grouped latency bars for fusion subgraphs on Apple M4."""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path
from statistics import median

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "results" / "native" / "fusion-price.jsonl"
OUT = ROOT / "results" / "native"
SKILL = Path("/Users/sorenliang/.codex/skills/nature-figure/scripts")
sys.path.insert(0, str(SKILL))
from audit_panel_alignment import require_matplotlib_panel_alignment

METHODS = (
    ("torch", "PyTorch", "#d0cdc6"),
    ("inductor", "TorchInductor", "#8aa0b5"),
    ("independent", "FOLDA independent", "#5c7896"),
    ("composed", "FOLDA", "#173b63"),
)
RESIDUAL = (
    ("residual-80-640", "80×640"),
    ("residual-193-1025", "193×1025"),
    ("residual-256-2048", "256×2048"),
    ("residual-384-3072", "384×3072"),
    ("residual-144-1536", "144×1536"),
)
QWEN = (
    ("qheads-128-r4", "Q heads\n128, r=4"),
    ("qheads-128-full", "Q heads\n128, full"),
    ("qheads-512-r2", "Q heads\n512, r=2"),
    ("swiglu-128-r1", "SwiGLU\n128, r=1"),
)

mpl.rcParams.update({
    "font.family": "Times New Roman",
    "font.size": 8,
    "axes.labelsize": 8,
    "axes.titlesize": 8,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "legend.fontsize": 7.5,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
    "axes.spines.right": False,
    "axes.spines.top": False,
    "axes.linewidth": 0.6,
    "legend.frameon": False,
    "hatch.linewidth": 0.4,
})


def load(path: Path):
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    buckets = {}
    for row in rows:
        if "median_ns" not in row:
            raise ValueError("incomplete fusion record")
        buckets.setdefault(row["name"], []).append(row)
    return buckets


def summarize(group, key, scale):
    values = [item["median_ns"][key] / scale for item in group]
    center = median(values)
    return center, center - min(values), max(values) - center


def draw(ax, names, buckets, scale, ylabel):
    x = np.arange(len(names))
    width = 0.18
    offsets = (np.arange(len(METHODS)) - 1.5) * width
    for offset, (key, label, color) in zip(offsets, METHODS):
        centers, lows, highs = [], [], []
        for name, _ in names:
            center, low, high = summarize(buckets[name], key, scale)
            centers.append(center)
            lows.append(low)
            highs.append(high)
        ax.bar(
            x + offset, centers, width * 0.92, label=label, color=color,
            edgecolor="#1a1a1a", linewidth=0.4,
            yerr=np.vstack([lows, highs]),
            error_kw={"elinewidth": 0.6, "capthick": 0.6, "capsize": 1.6,
                      "ecolor": "#222222"},
            zorder=3,
        )
    ax.set_xticks(x, [label for _, label in names])
    ax.set_ylabel(ylabel)
    ax.set_xlim(-0.55, len(names) - 0.45)
    ax.yaxis.grid(True, color="#e4e2dc", linewidth=0.5, zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(length=2.5, width=0.6)


def write_source(buckets):
    path = OUT / "fusion-latency.csv"
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["name", "method", "seed", "median_ns", "latency_us"])
        for name, group in buckets.items():
            for row in group:
                for key, _, _ in METHODS:
                    ns = row["median_ns"][key]
                    writer.writerow([name, key, row["seed"], ns, ns / 1e3])
    return path


def main():
    buckets = load(DATA)
    missing = [name for name, _ in RESIDUAL + QWEN if name not in buckets]
    if missing:
        raise SystemExit("missing cases: " + ", ".join(missing))
    OUT.mkdir(parents=True, exist_ok=True)
    write_source(buckets)

    fig, (left, right) = plt.subplots(
        1, 2, figsize=(7.20, 3.15),
        gridspec_kw={"width_ratios": [1.18, 1.0]},
    )
    fig.subplots_adjust(left=0.08, right=0.985, bottom=0.20, top=0.82, wspace=0.28)
    draw(left, RESIDUAL, buckets, 1e3, "Latency (µs)")
    draw(right, QWEN, buckets, 1e6, "Latency (ms)")
    left.set_xlabel("Residual fusion")
    right.set_xlabel("Qwen-shaped fusion")
    left.text(-0.14, 1.08, "a", transform=left.transAxes, fontsize=9,
              fontweight="bold", va="bottom")
    right.text(-0.16, 1.08, "b", transform=right.transAxes, fontsize=9,
               fontweight="bold", va="bottom")
    handles, labels = left.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4,
               bbox_to_anchor=(0.53, 0.98), handlelength=1.2, columnspacing=1.1)

    stem = OUT / "fusion-latency"
    require_matplotlib_panel_alignment(
        fig,
        json_out=str(stem) + ".alignment.json",
        overlay_svg=str(stem) + ".alignment.svg",
        tolerance_pt=1.5,
        gutter_tolerance_pt=1.5,
        strict=False,
    )
    fig.savefig(f"{stem}.pdf")
    fig.savefig(f"{stem}.svg")
    fig.savefig(f"{stem}.png", dpi=300)
    fig.savefig(f"{stem}.tiff", dpi=600)
    print("wrote", stem.with_suffix(".pdf"))


if __name__ == "__main__":
    main()
