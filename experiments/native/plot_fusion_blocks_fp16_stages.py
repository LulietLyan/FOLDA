#!/usr/bin/env python3
"""FP16 fusion-block latency split into internal stages on Apple M4."""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path
from statistics import median

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.legend_handler import HandlerPatch
from matplotlib.patches import Patch, Rectangle
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "fusion" / "fusion-blocks-fp16-stages.jsonl"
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
STAGE_PATTERNS = ("solid", "slash", "backslash", "cross", "horizontal")

mpl.rcParams.update({
    "font.family": "Times New Roman",
    "font.size": 7.5,
    "axes.labelsize": 7.5,
    "axes.titlesize": 8,
    "xtick.labelsize": 6.5,
    "ytick.labelsize": 7,
    "legend.fontsize": 6.0,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
    "axes.spines.right": False,
    "axes.spines.top": False,
    "axes.linewidth": 0.6,
    "legend.frameon": False,
})


def clip_segment(p, q, left, bottom, right, top):
    x0, y0 = float(p[0]), float(p[1])
    dx, dy = float(q[0]) - x0, float(q[1]) - y0
    t0, t1 = 0.0, 1.0
    for p_coef, q_coef in (
        (-dx, x0 - left),
        (dx, right - x0),
        (-dy, y0 - bottom),
        (dy, top - y0),
    ):
        if p_coef == 0:
            if q_coef < 0:
                return None
            continue
        t = q_coef / p_coef
        if p_coef < 0:
            if t > t1:
                return None
            if t > t0:
                t0 = t
        else:
            if t < t0:
                return None
            if t < t1:
                t1 = t
    if t0 > t1:
        return None
    return (
        (x0 + t0 * dx, y0 + t0 * dy),
        (x0 + t1 * dx, y0 + t1 * dy),
    )


def pattern_segments(pattern, left, bottom, right, top, spacing):
    if pattern == "solid" or right <= left or top <= bottom:
        return []
    segments = []
    if pattern in ("slash", "cross"):
        start = left - (top - bottom)
        pos = start
        while pos < right:
            segments.append(((pos, bottom), (pos + (top - bottom), top)))
            pos += spacing
    if pattern in ("backslash", "cross"):
        start = left
        pos = start
        while pos < right + (top - bottom):
            segments.append(((pos, bottom), (pos - (top - bottom), top)))
            pos += spacing
    if pattern == "horizontal":
        pos = bottom + spacing
        while pos < top:
            segments.append(((left, pos), (right, pos)))
            pos += spacing
    return segments


def draw_pattern(ax, left, bottom, width, height, pattern, spacing_pt=3.2):
    if pattern == "solid" or width <= 0 or height <= 0:
        return
    right = left + width
    top = bottom + height
    p0 = ax.transData.transform((left, bottom))
    p1 = ax.transData.transform((right, top))
    x0, y0 = min(p0[0], p1[0]), min(p0[1], p1[1])
    x1, y1 = max(p0[0], p1[0]), max(p0[1], p1[1])
    inv = ax.transData.inverted()
    for start, end in pattern_segments(pattern, x0, y0, x1, y1, spacing_pt):
        clipped = clip_segment(start, end, x0, y0, x1, y1)
        if clipped is None:
            continue
        data = inv.transform([clipped[0], clipped[1]])
        ax.plot(
            [data[0][0], data[1][0]],
            [data[0][1], data[1][1]],
            color="#1a1a1a", linewidth=0.4, solid_capstyle="butt",
            zorder=4, clip_on=True,
        )


class StageHandler(HandlerPatch):
    def __init__(self, pattern):
        super().__init__()
        self.pattern = pattern

    def create_artists(
        self, legend, orig_handle, xdescent, ydescent, width, height, fontsize, trans,
    ):
        rect = Rectangle(
            (-xdescent, -ydescent), width, height,
            facecolor="#d9d9d9", edgecolor="#1a1a1a", linewidth=0.4,
        )
        artists = [rect]
        left, bottom = -xdescent, -ydescent
        right, top = left + width, bottom + height
        for start, end in pattern_segments(self.pattern, left, bottom, right, top, 3.0):
            clipped = clip_segment(start, end, left, bottom, right, top)
            if clipped is None:
                continue
            artists.append(plt.Line2D(
                [clipped[0][0], clipped[1][0]],
                [clipped[0][1], clipped[1][1]],
                color="#1a1a1a", linewidth=0.4, solid_capstyle="butt",
            ))
        for artist in artists:
            artist.set_transform(trans)
        return artists


def load(path: Path):
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    buckets = {}
    for row in rows:
        if "median_ns" not in row or "stages" not in row:
            raise ValueError(f"incomplete record: {row.get('name')} M={row.get('m')}")
        buckets.setdefault((row["name"], row["m"]), []).append(row)
    return buckets


def stage_table(group, method, stages):
    shares = {stage: [] for stage in stages}
    for row in group:
        values = row["median_ns"][method]
        denom = sum(float(values.get(stage, 0.0)) for stage in stages)
        if denom <= 0:
            raise ValueError(f"empty stages {row['name']} {method}")
        for stage in stages:
            shares[stage].append(float(values.get(stage, 0.0)) / denom)
    return {stage: median(shares[stage]) for stage in stages}


def normalized_latency(group, method):
    values = []
    for row in group:
        fastest = min(float(row["median_ns"][key]["total"]) for key, _, _ in METHODS)
        values.append(float(row["median_ns"][method]["total"]) / fastest)
    return median(values), min(values), max(values)


def write_source(buckets):
    path = ROOT / "data" / "fusion" / "fusion-blocks-fp16-stages.csv"
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow([
            "name", "m", "method", "seed", "stage", "stage_ns", "total_ns", "share",
        ])
        for name in OPERATORS:
            for m in TOKENS:
                for row in buckets[(name, m)]:
                    for method, _, _ in METHODS:
                        values = row["median_ns"][method]
                        total = float(values["total"])
                        for stage in row["stages"]:
                            stage_ns = float(values.get(stage, 0.0))
                            writer.writerow([
                                name, m, method, row["seed"], stage,
                                stage_ns, total, stage_ns / total if total else 0.0,
                            ])
    return path


def draw(ax, name, buckets, show_ylabel):
    stages = buckets[(name, TOKENS[0])][0]["stages"]
    x = np.arange(len(TOKENS))
    width = 0.16
    offsets = (np.arange(len(METHODS)) - 1.5) * width
    ymax = 0.0
    hatches = []
    for offset, (key, _label, color) in zip(offsets, METHODS):
        for i, m in enumerate(TOKENS):
            group = buckets[(name, m)]
            shares = stage_table(group, key, stages)
            scale, low, high = normalized_latency(group, key)
            bottom = 0.0
            for stage_index, stage in enumerate(stages):
                height = shares[stage] * scale
                left = x[i] + offset - width * 0.46
                ax.bar(
                    x[i] + offset, height, width * 0.92, bottom=bottom,
                    color=color, edgecolor="#1a1a1a", linewidth=0.25, zorder=3,
                )
                hatches.append((left, bottom, width * 0.92, height, STAGE_PATTERNS[stage_index]))
                bottom += height
            ax.errorbar(
                x[i] + offset, scale,
                yerr=[[scale - low], [high - scale]],
                fmt="none", ecolor="#222222", elinewidth=0.45,
                capthick=0.45, capsize=1.0, zorder=5,
            )
            ymax = max(ymax, high)
    ax.set_xticks(x, [f"M={m}" for m in TOKENS])
    ax.set_title(name, pad=4, fontweight="bold")
    ax.set_ylim(0, max(1.35, ymax * 1.18))
    ax.set_xlim(-0.58, len(TOKENS) - 0.42)
    for left, bottom, bar_width, height, pattern in hatches:
        draw_pattern(ax, left, bottom, bar_width, height, pattern, spacing_pt=5.2)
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
        ax.set_ylabel("Normalized latency", fontweight="bold")
    handles = [
        Patch(facecolor="#d9d9d9", edgecolor="#1a1a1a", linewidth=0.4, label=stage)
        for stage in stages
    ]
    ax.legend(
        handles, stages, loc="upper center", bbox_to_anchor=(0.5, -0.34),
        ncol=2 if len(stages) >= 3 else len(stages),
        handlelength=1.05, columnspacing=0.45, labelspacing=0.22,
        borderaxespad=0.0, fontsize=5.5,
        handler_map={
            handle: StageHandler(STAGE_PATTERNS[index])
            for index, handle in enumerate(handles)
        },
    )


def main():
    buckets = load(DATA)
    missing = [(name, m) for name in OPERATORS for m in TOKENS
               if (name, m) not in buckets]
    if missing:
        raise SystemExit("missing cases: " + ", ".join(f"{n}:{m}" for n, m in missing))
    short = [
        (name, m) for name in OPERATORS for m in TOKENS
        if len(buckets[(name, m)]) < 3
    ]
    if short:
        raise SystemExit("need three seeds: " + ", ".join(f"{n}:{m}" for n, m in short))
    (ROOT / "data" / "fusion").mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    write_source(buckets)

    fig, axes = plt.subplots(2, 6, figsize=(7.20, 6.70), sharey=False)
    fig.subplots_adjust(left=0.07, right=0.99, bottom=0.16, top=0.91,
                        wspace=0.46, hspace=0.82)
    for i, name in enumerate(OPERATORS):
        ax = axes[i // 6][i % 6]
        draw(ax, name, buckets, show_ylabel=(i % 6 == 0))
    handles, labels = [], []
    for _key, label, color in METHODS:
        handles.append(Patch(facecolor=color, edgecolor="#1a1a1a", linewidth=0.3))
        labels.append(label)
    fig.legend(handles, labels, loc="upper center", ncol=4,
               bbox_to_anchor=(0.53, 0.985), handlelength=1.15, columnspacing=0.9)

    stem = OUT / "fusion-blocks-fp16-stages"
    require_matplotlib_panel_alignment(
        fig,
        json_out=str(stem) + ".alignment.json",
        overlay_svg=str(stem) + ".alignment.svg",
        tolerance_pt=1.5,
        gutter_tolerance_pt=1.5,
        require_panel_labels=False,
        strict=True,
    )
    fig.savefig(f"{stem}.pdf")
    fig.savefig(f"{stem}.svg")
    fig.savefig(f"{stem}.png", dpi=300)
    fig.savefig(f"{stem}.tiff", dpi=600)
    print("wrote", stem.with_suffix(".pdf"))


if __name__ == "__main__":
    main()
