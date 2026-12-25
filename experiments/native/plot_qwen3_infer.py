#!/usr/bin/env python3
"""Qwen3-8B FP16 end-to-end latency on Apple M4, prefill plus decode."""
from __future__ import annotations

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
from statistics import median

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.legend_handler import HandlerPatch
from matplotlib.patches import Patch, Rectangle
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "inference"
OUT = ROOT / "figures" / "inference"
SKILL = Path("/Users/sorenliang/.codex/skills/nature-figure/scripts")
sys.path.insert(0, str(SKILL))
from audit_panel_alignment import require_matplotlib_panel_alignment

# Order: baselines first, llama.cpp immediately before FOLDA.
METHODS = (
    ("pytorch", "PyTorch", "#1F6BFF"),
    ("compile", "torch.compile", "#00D1B2"),
    ("llama", "llama.cpp", "#B14BFF"),
    ("folda", "FOLDA", "#FF2E63"),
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


def hatch_lines(ax, left, bottom, width, height, spacing_pt=3.4):
    if width <= 0 or height <= 0:
        return
    right = left + width
    top = bottom + height
    p0 = ax.transData.transform((left, bottom))
    p1 = ax.transData.transform((right, top))
    x0, y0 = min(p0[0], p1[0]), min(p0[1], p1[1])
    x1, y1 = max(p0[0], p1[0]), max(p0[1], p1[1])
    inv = ax.transData.inverted()
    start = x0 - (y1 - y0)
    stop = x1
    if not np.isfinite([start, stop, spacing_pt]).all() or spacing_pt <= 0:
        return
    count = int(np.ceil((stop - start) / spacing_pt)) + 1
    if count > 400:
        return
    for index in range(count):
        pos = start + index * spacing_pt
        display = [(pos, y0), (pos + (y1 - y0), y1)]
        data = inv.transform(display)
        clipped = clip_segment(
            data[0], data[1], left, bottom, right, top,
        )
        if clipped is None:
            continue
        ax.plot(
            [clipped[0][0], clipped[1][0]],
            [clipped[0][1], clipped[1][1]],
            color="#1a1a1a", linewidth=0.45, solid_capstyle="butt",
            zorder=4, clip_on=True,
        )


class HatchHandler(HandlerPatch):
    def create_artists(
        self, legend, orig_handle, xdescent, ydescent, width, height, fontsize, trans,
    ):
        rect = Rectangle(
            (-xdescent, -ydescent), width, height,
            facecolor=orig_handle.get_facecolor(),
            edgecolor=orig_handle.get_edgecolor(),
            linewidth=orig_handle.get_linewidth(),
        )
        artists = [rect]
        step = 3.2
        pos = -height
        while pos < width:
            clipped = clip_segment(
                (pos, 0.0), (pos + height, height),
                0.0, 0.0, width, height,
            )
            if clipped is not None:
                artists.append(plt.Line2D(
                    [clipped[0][0] - xdescent, clipped[1][0] - xdescent],
                    [clipped[0][1] - ydescent, clipped[1][1] - ydescent],
                    color="#1a1a1a", linewidth=0.45, solid_capstyle="butt",
                ))
            pos += step
        for artist in artists:
            artist.set_transform(trans)
        return artists


def median_seconds(samples, fallback_ms):
    if samples:
        return median(samples)
    return fallback_ms / 1000.0


def load():
    folda_prefill = json.loads((DATA / "qwen3-fp16-folda-compiled-batch-prefill.json").read_text())
    folda_decode = json.loads((DATA / "qwen3-fp16-folda-compiled-batch-decode.json").read_text())
    pytorch_prefill = json.loads((DATA / "pytorch-batch-prefill.json").read_text())
    pytorch_decode = json.loads((DATA / "pytorch-eager-batch-decode.json").read_text())
    compile_prefill = json.loads((DATA / "pytorch-compile-batch-prefill.json").read_text())
    compile_decode = json.loads((DATA / "pytorch-compile-batch-decode.json").read_text())
    llama_rows = [
        json.loads(line)
        for line in (DATA / "llama-batched-decode.jsonl").read_text().splitlines()
        if line.startswith("{")
    ]

    latency = {
        "prefill": {method: {} for method, _, _ in METHODS},
        "decode": {method: {} for method, _, _ in METHODS},
    }
    for row in folda_prefill["rows"]:
        latency["prefill"]["folda"][(row["length"], row["batch"])] = median_seconds(
            row.get("prefill_samples_s"), row["prefill_ms"]
        )
    for row in folda_decode["rows"]:
        latency["decode"]["folda"][(row["length"], row["batch"])] = median_seconds(
            row.get("decode_samples_s"), row["decode_ms"]
        )
    for row in pytorch_prefill["rows"]:
        latency["prefill"]["pytorch"][(row["length"], row["batch"])] = median_seconds(
            row.get("prefill_samples_s"), row["prefill_ms"]
        )
    for row in pytorch_decode["rows"]:
        latency["decode"]["pytorch"][(row["length"], row["batch"])] = median_seconds(
            row.get("decode_samples_s"), row["decode_ms"]
        )
    for row in compile_prefill["rows"]:
        latency["prefill"]["compile"][(row["length"], row["batch"])] = median_seconds(
            row.get("prefill_samples_s"), row["prefill_ms"]
        )
    for row in compile_decode["rows"]:
        latency["decode"]["compile"][(row["length"], row["batch"])] = median_seconds(
            row.get("decode_samples_s"), row["decode_ms"]
        )

    llama_groups = defaultdict(list)
    for row in llama_rows:
        llama_groups[(row["pp"], row["pl"])].append(row)
    for key, rows in llama_groups.items():
        latency["prefill"]["llama"][key] = median(row["t_pp"] for row in rows)
        latency["decode"]["llama"][key] = median(row["t_tg"] for row in rows)

    missing = [
        (phase, method, length, batch)
        for phase in ("prefill", "decode")
        for method, _, _ in METHODS
        for length in LENGTHS
        for batch in BATCHES
        if (length, batch) not in latency[phase][method]
    ]
    if missing:
        raise SystemExit(f"missing measurements: {missing}")
    return latency


def write_source(latency):
    path = DATA / "qwen3-fp16-infer.csv"
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow([
            "length", "batch", "method",
            "prefill_s", "decode_s", "total_s",
        ])
        for method, _, _ in METHODS:
            for length in LENGTHS:
                for batch in BATCHES:
                    key = (length, batch)
                    prefill = latency["prefill"][method][key]
                    decode = latency["decode"][method][key]
                    writer.writerow([
                        length, batch, method, prefill, decode, prefill + decode,
                    ])
    return path


def draw_panel(ax, latency, length):
    x = np.arange(len(BATCHES))
    width = 0.18
    offsets = (np.arange(len(METHODS)) - 1.5) * width
    for offset, (key, _label, color) in zip(offsets, METHODS):
        prefill = [latency["prefill"][key][(length, batch)] for batch in BATCHES]
        decode = [latency["decode"][key][(length, batch)] for batch in BATCHES]
        ax.bar(
            x + offset, prefill, width * 0.92, color=color,
            edgecolor="#1a1a1a", linewidth=0.3, zorder=3,
        )
        bar_width = width * 0.92
        ax.bar(
            x + offset, decode, bar_width, bottom=prefill,
            color=color, edgecolor="#1a1a1a", linewidth=0.3, zorder=3,
        )
        ax._decode_hatches = getattr(ax, "_decode_hatches", [])
        for batch_x, base, height in zip(x + offset, prefill, decode):
            ax._decode_hatches.append(
                (batch_x - bar_width / 2, base, bar_width, height)
            )
    ax.set_xticks(x, [str(batch) for batch in BATCHES])
    ax.set_xlabel("Batch size")
    ax.set_ylabel("Latency (s)", fontweight="bold")
    ax.set_title(f"Qwen3-8B, {length} tokens", pad=3, fontweight="bold")
    ax.set_xlim(-0.55, len(BATCHES) - 0.45)
    ax.yaxis.grid(True, color="#eceae4", linewidth=0.5, zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(length=2.2, width=0.6)
    ymax = max(
        latency["prefill"][key][(length, batch)] + latency["decode"][key][(length, batch)]
        for key, _, _ in METHODS
        for batch in BATCHES
    )
    ax.set_ylim(0, ymax * 1.12)


def apply_hatches(fig, axes):
    fig.canvas.draw()
    for ax in axes:
        for left, bottom, width, height in getattr(ax, "_decode_hatches", []):
            hatch_lines(ax, left, bottom, width, height)


def main():
    latency = load()
    DATA.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    write_source(latency)

    fig, axes = plt.subplots(1, 2, figsize=(7.20, 3.15))
    fig.subplots_adjust(left=0.08, right=0.985, bottom=0.16, top=0.82, wspace=0.28)
    for ax, length in zip(axes, LENGTHS):
        draw_panel(ax, latency, length)
    apply_hatches(fig, axes)
    for i, ax in enumerate(axes):
        ax.text(
            -0.14, 1.08, chr(ord("a") + i), transform=ax.transAxes,
            fontsize=9, fontweight="bold", va="bottom",
        )

    method_handles = [
        Patch(facecolor=color, edgecolor="#1a1a1a", linewidth=0.3, label=label)
        for _key, label, color in METHODS
    ]
    prefill_handle = Patch(
        facecolor="#f4f4f4", edgecolor="#1a1a1a", linewidth=0.3, label="Prefill",
    )
    decode_handle = Patch(
        facecolor="#f4f4f4", edgecolor="#1a1a1a", linewidth=0.3, label="Decode",
    )
    fig.legend(
        handles=method_handles + [prefill_handle, decode_handle],
        loc="upper center", ncol=6, bbox_to_anchor=(0.53, 0.98),
        handlelength=1.2, columnspacing=1.0,
        handler_map={decode_handle: HatchHandler()},
    )

    stem = OUT / "qwen3-fp16-infer"
    require_matplotlib_panel_alignment(
        fig,
        json_out=str(stem) + ".alignment.json",
        overlay_svg=str(stem) + ".alignment.svg",
        tolerance_pt=1.5,
        gutter_tolerance_pt=1.5,
        strict=True,
    )
    fig.savefig(f"{stem}.pdf")
    fig.savefig(f"{stem}.svg")
    fig.savefig(f"{stem}.png", dpi=300)
    fig.savefig(f"{stem}.tiff", dpi=600)
    print("wrote", stem.with_suffix(".pdf"))


if __name__ == "__main__":
    main()
