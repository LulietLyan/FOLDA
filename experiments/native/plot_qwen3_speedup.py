#!/usr/bin/env python3
"""End-to-end Qwen3-8B FP16 speedup of FOLDA over each baseline."""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "inference"
OUT = ROOT / "figures" / "inference"
SKILL = Path("/Users/sorenliang/.codex/skills/nature-figure/scripts")
sys.path.insert(0, str(SKILL))
from audit_panel_alignment import require_matplotlib_panel_alignment

BASELINES = (
    ("pytorch", "PyTorch"),
    ("compile", "torch.compile"),
    ("llama", "llama.cpp"),
)
LENGTHS = (128, 512)
BATCHES = (1, 2, 4, 8, 16)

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
    "axes.linewidth": 0.6,
})


def load():
    latency = {}
    with (DATA / "qwen3-fp16-infer.csv").open() as handle:
        for row in csv.DictReader(handle):
            latency[(int(row["length"]), int(row["batch"]), row["method"])] = float(
                row["total_s"]
            )
    missing = [
        (length, batch, method)
        for length in LENGTHS
        for batch in BATCHES
        for method in ("folda",) + tuple(key for key, _ in BASELINES)
        if (length, batch, method) not in latency
    ]
    if missing:
        raise SystemExit(f"missing measurements: {missing}")
    return latency


def speedup_table(latency):
    table = {}
    for key, _label in BASELINES:
        matrix = np.zeros((len(LENGTHS), len(BATCHES)))
        for i, length in enumerate(LENGTHS):
            for j, batch in enumerate(BATCHES):
                matrix[i, j] = (
                    latency[(length, batch, key)] / latency[(length, batch, "folda")]
                )
        table[key] = matrix
    return table


def write_source(table):
    path = DATA / "qwen3-fp16-speedup.csv"
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["baseline", "length", "batch", "speedup"])
        for key, _label in BASELINES:
            for i, length in enumerate(LENGTHS):
                for j, batch in enumerate(BATCHES):
                    writer.writerow([key, length, batch, table[key][i, j]])
    return path


def text_color(rgba):
    red, green, blue, _alpha = rgba
    luminance = 0.299 * red + 0.587 * green + 0.114 * blue
    return "#111111" if luminance > 0.55 else "#ffffff"


def main():
    latency = load()
    table = speedup_table(latency)
    DATA.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    write_source(table)
    logs = {key: np.log2(table[key]) for key, _label in BASELINES}
    flat = np.concatenate([logs[key].ravel() for key, _label in BASELINES])
    norm = TwoSlopeNorm(vmin=float(flat.min()), vcenter=0.0, vmax=float(flat.max()))
    cmap = plt.get_cmap("RdBu_r")

    fig, axes = plt.subplots(1, 3, figsize=(7.20, 2.95))
    fig.subplots_adjust(left=0.08, right=0.86, bottom=0.22, top=0.78, wspace=0.42)
    image = None
    for index, (ax, (key, label)) in enumerate(zip(axes, BASELINES)):
        image = ax.imshow(
            logs[key], cmap=cmap, norm=norm, aspect="auto", origin="upper",
        )
        for i in range(len(LENGTHS)):
            for j in range(len(BATCHES)):
                value = table[key][i, j]
                label_text = f"{value:.2f}×" if value < 10 else f"{value:.1f}×"
                ax.text(
                    j, i, label_text,
                    ha="center", va="center", fontsize=6.5,
                    color=text_color(cmap(norm(logs[key][i, j]))),
                )
        ax.set_xticks(range(len(BATCHES)), [str(batch) for batch in BATCHES])
        ax.set_yticks(range(len(LENGTHS)), [str(length) for length in LENGTHS])
        ax.set_xlabel("Batch size")
        if index == 0:
            ax.set_ylabel("Prompt length", fontweight="bold")
        ax.set_title(f"vs {label}", pad=4, fontweight="bold")
        ax.tick_params(length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.text(
            -0.18, 1.12, chr(ord("a") + index), transform=ax.transAxes,
            fontsize=9, fontweight="bold", va="bottom",
        )

    colorbar = fig.colorbar(
        image, ax=list(axes), fraction=0.046, pad=0.04, shrink=0.92,
    )
    ticks = [-0.5, 0.0, 1.0, 2.0, 3.0, 4.0]
    colorbar.set_ticks(ticks)
    colorbar.set_ticklabels(["0.7×", "1×", "2×", "4×", "8×", "16×"])
    colorbar.set_label("FOLDA speedup", fontweight="bold")
    colorbar.ax.tick_params(labelsize=7, length=2.0, width=0.5)
    colorbar.outline.set_linewidth(0.5)
    colorbar.ax.yaxis.set_ticks_position("right")

    stem = OUT / "qwen3-fp16-speedup"
    require_matplotlib_panel_alignment(
        fig,
        json_out=str(stem) + ".alignment.json",
        overlay_svg=str(stem) + ".alignment.svg",
        exclude_axes=[colorbar.ax],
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
