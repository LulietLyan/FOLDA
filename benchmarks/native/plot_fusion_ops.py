#!/usr/bin/env python3
"""Mirage-style fusion-operator comparison on Apple M4."""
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
DATA = ROOT / "results" / "native" / "fusion-ops.jsonl"
OUT = ROOT / "results" / "native"
SKILL = Path("/Users/sorenliang/.codex/skills/nature-figure/scripts")
sys.path.insert(0, str(SKILL))
from audit_panel_alignment import require_matplotlib_panel_alignment

METHODS = (
    ("torch", "PyTorch", "#d0cdc6"),
    ("inductor", "TorchInductor", "#8aa0b5"),
    ("independent", "FOLDA independent", "#5c7896"),
    ("folda", "FOLDA", "#c46b2c"),
)
OPERATORS = ("Q", "QKV", "O residual", "SwiGLU", "FFN", "FFN residual")
TOKENS = (1, 128, 512)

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
})


def load(path: Path):
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    buckets = {}
    for row in rows:
        if "median_ns" not in row:
            raise ValueError(f"incomplete record: {row.get('name')} M={row.get('m')}")
        if "inductor" not in row["median_ns"]:
            raise ValueError("TorchInductor missing")
        buckets.setdefault((row["name"], row["m"]), []).append(row)
    return buckets


def relative(group, key):
    values = []
    for item in group:
        best = min(item["median_ns"][name] for name, _, _ in METHODS)
        values.append(best / item["median_ns"][key])
    center = median(values)
    return center, center - min(values), max(values) - center


def speedup(group):
    values = []
    for item in group:
        best = min(item["median_ns"][key] for key in ("torch", "inductor"))
        values.append(best / item["median_ns"]["folda"])
    return median(values)


def write_source(buckets):
    path = OUT / "fusion-ops.csv"
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["name", "m", "method", "seed", "median_ns",
                         "relative_to_folda", "speedup_vs_best_baseline"])
        for name in OPERATORS:
            for m in TOKENS:
                for row in buckets[(name, m)]:
                    best_all = min(row["median_ns"][key] for key, _, _ in METHODS)
                    best_ext = min(row["median_ns"][key] for key in ("torch", "inductor"))
                    gain = best_ext / row["median_ns"]["folda"]
                    for key, _, _ in METHODS:
                        ns = row["median_ns"][key]
                        writer.writerow([
                            name, m, key, row["seed"], ns,
                            best_all / ns, gain,
                        ])
    return path


def draw(ax, name, buckets, show_ylabel):
    x = np.arange(len(TOKENS))
    width = 0.18
    offsets = (np.arange(len(METHODS)) - 1.5) * width
    for offset, (key, label, color) in zip(offsets, METHODS):
        centers, lows, highs = [], [], []
        for m in TOKENS:
            center, low, high = relative(buckets[(name, m)], key)
            centers.append(center)
            lows.append(low)
            highs.append(high)
        ax.bar(
            x + offset, centers, width * 0.92, label=label, color=color,
            edgecolor="#1a1a1a", linewidth=0.35,
            yerr=np.vstack([lows, highs]),
            error_kw={"elinewidth": 0.5, "capthick": 0.5, "capsize": 1.2,
                      "ecolor": "#222222"},
            zorder=3,
        )
    for i, m in enumerate(TOKENS):
        gain = speedup(buckets[(name, m)])
        top = relative(buckets[(name, m)], "folda")[0]
        ax.text(x[i] + offsets[-1], max(top, 1.0) + 0.05, f"{gain:.1f}x",
                ha="center", va="bottom", fontsize=7.5, color="#8a3d12")
    ax.set_xticks(x, [f"M={m}" for m in TOKENS])
    ax.set_title(name, pad=3)
    ax.set_ylim(0, 1.28)
    ax.axhline(1.0, color="#bbbbbb", linewidth=0.5, zorder=1)
    ax.yaxis.grid(True, color="#eceae4", linewidth=0.5, zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(length=2.2, width=0.6)
    if show_ylabel:
        ax.set_ylabel("Relative performance")
    ax.set_xlim(-0.55, len(TOKENS) - 0.45)


def main():
    buckets = load(DATA)
    missing = [(name, m) for name in OPERATORS for m in TOKENS
               if (name, m) not in buckets]
    if missing:
        raise SystemExit("missing cases: " + ", ".join(f"{n}:{m}" for n, m in missing))
    OUT.mkdir(parents=True, exist_ok=True)
    write_source(buckets)

    fig, axes = plt.subplots(2, 3, figsize=(7.20, 4.35), sharey=False)
    fig.subplots_adjust(left=0.08, right=0.985, bottom=0.10, top=0.84,
                        wspace=0.28, hspace=0.42)
    for i, name in enumerate(OPERATORS):
        ax = axes[i // 3][i % 3]
        draw(ax, name, buckets, show_ylabel=(i % 3 == 0))
        ax.text(-0.18, 1.12, chr(ord("a") + i), transform=ax.transAxes,
                fontsize=9, fontweight="bold", va="bottom")
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4,
               bbox_to_anchor=(0.53, 0.98), handlelength=1.2, columnspacing=1.1)

    stem = OUT / "fusion-ops"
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
