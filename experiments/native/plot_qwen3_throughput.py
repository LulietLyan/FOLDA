#!/usr/bin/env python3
"""Qwen3-8B FP16 decode throughput: aggregate and per sequence."""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "inference"
OUT = ROOT / "figures" / "inference"
SKILL = Path("/Users/sorenliang/.codex/skills/nature-figure/scripts")
sys.path.insert(0, str(SKILL))
from audit_panel_alignment import require_matplotlib_panel_alignment

METHODS = (
    ("pytorch", "PyTorch", "#1F6BFF"),
    ("compile", "torch.compile", "#00D1B2"),
    ("llama", "llama.cpp", "#B14BFF"),
    ("folda", "FOLDA", "#FF2E63"),
)
LENGTHS = (128, 512)
BATCHES = (1, 2, 4, 8, 16)
GEN = 64

mpl.rcParams.update({
    "font.family": "Times New Roman",
    "font.size": 7.5,
    "axes.labelsize": 7.5,
    "axes.titlesize": 8,
    "xtick.labelsize": 7,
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


def load():
    decode = {method: {} for method, _, _ in METHODS}
    with (DATA / "qwen3-fp16-infer.csv").open() as handle:
        for row in csv.DictReader(handle):
            decode[row["method"]][(int(row["length"]), int(row["batch"]))] = float(
                row["decode_s"]
            )
    missing = [
        (method, length, batch)
        for method, _, _ in METHODS
        for length in LENGTHS
        for batch in BATCHES
        if (length, batch) not in decode[method]
    ]
    if missing:
        raise SystemExit(f"missing measurements: {missing}")
    return decode


def write_source(decode):
    path = DATA / "qwen3-fp16-throughput.csv"
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow([
            "length", "batch", "method", "decode_s",
            "aggregate_tok_s", "sequence_tok_s",
        ])
        for method, _, _ in METHODS:
            for length in LENGTHS:
                for batch in BATCHES:
                    seconds = decode[method][(length, batch)]
                    writer.writerow([
                        length, batch, method, seconds,
                        batch * GEN / seconds, GEN / seconds,
                    ])
    return path


def draw(ax, decode, length, kind):
    x = np.arange(len(BATCHES))
    width = 0.18
    offsets = (np.arange(len(METHODS)) - 1.5) * width
    peak = 0.0
    for offset, (key, _label, color) in zip(offsets, METHODS):
        values = []
        for batch in BATCHES:
            seconds = decode[key][(length, batch)]
            value = (batch * GEN / seconds) if kind == "aggregate" else (GEN / seconds)
            values.append(value)
            peak = max(peak, value)
        ax.bar(
            x + offset, values, width * 0.92, color=color,
            edgecolor="#1a1a1a", linewidth=0.3, zorder=3,
        )
    ax.set_xticks(x, [str(batch) for batch in BATCHES])
    ax.set_xlabel("Batch size")
    title = "Aggregate throughput" if kind == "aggregate" else "Per-sequence throughput"
    collapsed = GEN / decode["compile"][(512, 16)]
    if kind == "aggregate":
        collapsed *= 16
    ax.set_title(f"{title}\ntorch.compile batch 16: {collapsed:.2f}", pad=3, fontweight="bold")
    ax.set_xlim(-0.55, len(BATCHES) - 0.45)
    ax.set_ylim(0, peak * 1.16)
    ax.yaxis.grid(True, color="#eceae4", linewidth=0.5, zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(length=2.2, width=0.6)


def main():
    decode = load()
    DATA.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    write_source(decode)
    fig, axes = plt.subplots(1, 2, figsize=(7.20, 2.85))
    fig.subplots_adjust(left=0.09, right=0.985, bottom=0.18, top=0.74,
                        wspace=0.28)
    panels = (
        (0, "aggregate"),
        (1, "sequence"),
    )
    for index, (col, kind) in enumerate(panels):
        ax = axes[col]
        draw(ax, decode, 512, kind)
        ylabel = (
            "Aggregate throughput (tok/s)"
            if kind == "aggregate"
            else "Per-sequence throughput (tok/s)"
        )
        ax.set_ylabel(ylabel, fontweight="bold")
        ax.text(
            -0.16, 1.08, chr(ord("a") + index), transform=ax.transAxes,
            fontsize=9, fontweight="bold", va="bottom",
        )

    handles = [
        Patch(facecolor=color, edgecolor="#1a1a1a", linewidth=0.3, label=label)
        for _key, label, color in METHODS
    ]
    fig.legend(
        handles=handles, loc="upper center", ncol=4, bbox_to_anchor=(0.53, 0.98),
        handlelength=1.2, columnspacing=1.1,
    )

    stem = OUT / "qwen3-fp16-throughput"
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
