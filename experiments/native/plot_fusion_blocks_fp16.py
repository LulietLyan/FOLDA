#!/usr/bin/env python3
"""FP16 fusion-block comparison on Apple M4. Triton was not remeasured."""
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
DATA = ROOT / "data" / "fusion" / "fusion-blocks-fp16.jsonl"
OUT = ROOT / "figures" / "fusion"
SKILL = Path("/Users/sorenliang/.codex/skills/nature-figure/scripts")
sys.path.insert(0, str(SKILL))
from audit_panel_alignment import require_matplotlib_panel_alignment

METHODS = (
    ("torch", "PyTorch", "#1F6BFF"),
    ("inductor", "TorchInductor", "#00D1B2"),
    ("independent", "FOLDA independent", "#B14BFF"),
    ("folda", "FOLDA", "#FF2E63"),
)
OPERATORS = (
    "GQA", "QKNorm", "RMSNorm", "LoRA", "GatedMLP", "nTrans",
    "SwiGLU", "GLU", "FFN residual", "LoRA-MLP", "GQA residual", "QKNorm residual",
)
TOKENS = (32, 64, 128, 512)

mpl.rcParams.update({
    "font.family": "Times New Roman",
    "font.size": 7.5,
    "axes.labelsize": 7.5,
    "axes.titlesize": 8,
    "xtick.labelsize": 6.5,
    "ytick.labelsize": 7,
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
        missing = [key for key, _, _ in METHODS if row["median_ns"].get(key) is None]
        if missing:
            raise ValueError(f"missing methods {missing}: {row.get('name')} M={row.get('m')}")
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
    path = ROOT / "data" / "fusion" / "fusion-blocks-fp16.csv"
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["name", "m", "method", "seed", "median_ns",
                         "relative_performance", "speedup_vs_best_baseline"])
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
    width = 0.16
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
            edgecolor="#1a1a1a", linewidth=0.3,
            yerr=np.vstack([lows, highs]),
            error_kw={"elinewidth": 0.45, "capthick": 0.45, "capsize": 1.0,
                      "ecolor": "#222222"},
            zorder=3,
        )
    for i, m in enumerate(TOKENS):
        gain = speedup(buckets[(name, m)])
        top = max(relative(buckets[(name, m)], key)[0] for key, _, _ in METHODS)
        label = f"{gain:.2f}x" if gain < 10 else f"{gain:.1f}x"
        ax.text(x[i], max(top, 1.0) + 0.10, label,
                ha="center", va="bottom", fontsize=6.0, color="#E10600")
    ax.set_xticks(x, [f"M={m}" for m in TOKENS])
    ax.set_title(name, pad=3, fontweight="bold")
    ax.set_ylim(0, 1.42)
    ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.axhline(1.0, color="#bbbbbb", linewidth=0.5, zorder=1)
    ax.yaxis.grid(True, color="#eceae4", linewidth=0.5, zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(length=2.0, width=0.55, pad=3.0)
    for label in ax.get_xticklabels():
        label.set_rotation(90)
        label.set_rotation_mode("anchor")
        label.set_ha("right")
        label.set_va("center")
    if show_ylabel:
        ax.set_ylabel("Relative performance", fontweight="bold")
    ax.set_xlim(-0.58, len(TOKENS) - 0.42)


def main():
    buckets = load(DATA)
    missing = [(name, m) for name in OPERATORS for m in TOKENS
               if (name, m) not in buckets]
    if missing:
        raise SystemExit("missing cases: " + ", ".join(f"{n}:{m}" for n, m in missing))
    (ROOT / "data" / "fusion").mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    write_source(buckets)

    fig, axes = plt.subplots(2, 6, figsize=(7.20, 5.70), sharey=True)
    fig.subplots_adjust(left=0.07, right=0.99, bottom=0.12, top=0.87,
                        wspace=0.32, hspace=0.70)
    for i, name in enumerate(OPERATORS):
        ax = axes[i // 6][i % 6]
        draw(ax, name, buckets, show_ylabel=(i % 6 == 0))
        ax.text(-0.22, 1.14, chr(ord("a") + i), transform=ax.transAxes,
                fontsize=9, fontweight="bold", va="bottom")
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4,
               bbox_to_anchor=(0.53, 0.985), handlelength=1.15, columnspacing=0.9)

    stem = OUT / "fusion-blocks-fp16"
    require_matplotlib_panel_alignment(
        fig,
        json_out=str(stem) + ".alignment.json",
        overlay_svg=str(stem) + ".alignment.svg",
        tolerance_pt=1.5,
        gutter_tolerance_pt=1.5,
        require_panel_labels=True,
        strict=True,
    )
    fig.savefig(f"{stem}.pdf")
    fig.savefig(f"{stem}.svg")
    fig.savefig(f"{stem}.png", dpi=300)
    fig.savefig(f"{stem}.tiff", dpi=600)
    print("wrote", stem.with_suffix(".pdf"))


if __name__ == "__main__":
    main()
