#!/usr/bin/env python3
"""3D GEMM volume maps using the MpGEMM figure layout."""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
from mpl_toolkits.mplot3d import proj3d

ROOT = Path(__file__).resolve().parents[2]
CSV_PATH = ROOT / "results" / "gemm" / "steady_volume.csv"
OUT_DIR = ROOT / "results" / "gemm"

DIMS = np.array(
    [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384],
    dtype=float,
)
POW_LABELS = [rf"$2^{{{i}}}$" for i in range(15)]
AXIS3D_IDX = list(range(0, 15, 2))
SLICE_STYLE = {
    "b": {"color": "#b23a48", "plane": "k", "value": 12.0},
    "c": {"color": "#0f6e6b", "plane": "m", "value": 0.0},
    "d": {"color": "#c47b17", "plane": "n", "value": 12.0},
}
VMIN = 0.0
VCENTER = 100.0
VMAX = 200.0
ELEV = 36.0
AZIM = -58.0


def load_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != 15 ** 3:
        raise SystemExit(f"expected 3375 rows, found {len(rows)}")
    if any(r.get("status") != "ok" for r in rows):
        raise SystemExit("incomplete valid shape map")
    if any(int(r["ok_row"]) != 1 or int(r["ok_folda"]) != 1 for r in rows):
        raise SystemExit("correctness failure in shape map")
    return rows


def lookup(rows: list[dict[str, str]], field: str) -> dict[tuple[int, int, int], float]:
    return {
        (int(r["m"]), int(r["n"]), int(r["k"])): float(r[field]) for r in rows
    }


def log_edges(values: np.ndarray) -> np.ndarray:
    edges = np.empty(len(values) + 1, dtype=float)
    edges[1:-1] = np.sqrt(values[:-1] * values[1:])
    edges[0] = values[0] / np.sqrt(2.0)
    edges[-1] = values[-1] * np.sqrt(2.0)
    return edges


def make_cmap():
    return LinearSegmentedColormap.from_list(
        "mpg_seq",
        [
            (0.00, "#f7f4ee"),
            (0.28, "#e4e0d6"),
            (0.48, "#b7c2ce"),
            (0.62, "#5d738a"),
            (0.78, "#1f3a5f"),
            (1.00, "#071422"),
        ],
    )


def slice_mn(table, k_fixed: int) -> np.ndarray:
    grid = np.empty((len(DIMS), len(DIMS)))
    for i, m in enumerate(DIMS):
        for j, n in enumerate(DIMS):
            grid[i, j] = table[(int(m), int(n), k_fixed)]
    return grid


def slice_mk(table, n_fixed: int) -> np.ndarray:
    grid = np.empty((len(DIMS), len(DIMS)))
    for i, m in enumerate(DIMS):
        for j, k in enumerate(DIMS):
            grid[i, j] = table[(int(m), n_fixed, int(k))]
    return grid


def slice_nk(table, m_fixed: int) -> np.ndarray:
    grid = np.empty((len(DIMS), len(DIMS)))
    for i, k in enumerate(DIMS):
        for j, n in enumerate(DIMS):
            grid[i, j] = table[(m_fixed, int(n), int(k))]
    return grid


def draw_heatmap(ax, grid, xlabel, ylabel, title, cmap, norm, edge_color="#222222"):
    edges = log_edges(DIMS)
    mesh = ax.pcolormesh(edges, edges, grid, cmap=cmap, norm=norm, shading="flat")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log", base=2)
    ax.minorticks_off()
    ax.set_xlim(edges[0], edges[-1])
    ax.set_ylim(edges[0], edges[-1])
    ax.set_xticks(DIMS)
    ax.set_yticks(DIMS)
    ax.set_xticklabels(POW_LABELS, rotation=90, rotation_mode="anchor", ha="center")
    ax.set_yticklabels(POW_LABELS)
    ax.set_xlabel(xlabel, fontsize=11, fontweight="bold", labelpad=4)
    ax.set_ylabel(ylabel, fontsize=11, fontweight="bold", labelpad=2.5)
    ax.set_title("")
    ax.tick_params(axis="x", length=1.8, width=0.5, pad=5.0, labelsize=8.0)
    ax.tick_params(axis="y", length=1.8, width=0.5, pad=2.6, labelsize=8.0)
    ax.set_aspect("equal", adjustable="box")
    for spine in ax.spines.values():
        spine.set_linewidth(1.05)
        spine.set_linestyle((0, (3.4, 2.2)))
        spine.set_color(edge_color)
    return mesh


def style_3d(ax) -> None:
    ax.view_init(elev=ELEV, azim=AZIM)
    ticks = np.array(AXIS3D_IDX, dtype=float)
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_zticks(ticks)
    ax.set_xticklabels([])
    ax.set_yticklabels([])
    ax.set_zticklabels([])
    ax.set_xlim(-0.6, 14.6)
    ax.set_ylim(-0.6, 14.6)
    ax.set_zlim(-0.6, 14.6)
    ax.tick_params(axis="x", length=2.2, width=0.45, pad=0)
    ax.tick_params(axis="y", length=2.2, width=0.45, pad=0)
    ax.tick_params(axis="z", length=2.2, width=0.45, pad=0)
    ax.xaxis.pane.fill = False
    ax.yaxis.pane.fill = False
    ax.zaxis.pane.fill = False
    ax.xaxis.pane.set_edgecolor("#cccccc")
    ax.yaxis.pane.set_edgecolor("#cccccc")
    ax.zaxis.pane.set_edgecolor("#cccccc")
    ax.grid(True, linewidth=0.3, color="#d0d0d0")
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.line.set_color("#222222")


def draw_slice_frames(ax) -> None:
    """Outline the three extracted slices with light dashed rectangles."""
    lo, hi = 0.0, 14.0
    for style in SLICE_STYLE.values():
        value = style["value"]
        if style["plane"] == "k":
            xs, ys, zs = [lo, hi, hi, lo, lo], [lo, lo, hi, hi, lo], [value] * 5
        elif style["plane"] == "m":
            xs, ys, zs = [value] * 5, [lo, hi, hi, lo, lo], [lo, lo, hi, hi, lo]
        else:
            xs, ys, zs = [lo, hi, hi, lo, lo], [value] * 5, [lo, lo, hi, hi, lo]
        ax.plot(
            xs,
            ys,
            zs,
            color=style["color"],
            linestyle=(0, (3.2, 2.0)),
            linewidth=0.85,
            alpha=0.92,
            solid_capstyle="butt",
            zorder=20,
        )


def _display_point(ax, xyz: tuple[float, float, float]) -> np.ndarray:
    projected = proj3d.proj_transform(xyz[0], xyz[1], xyz[2], ax.get_proj())
    return np.asarray(ax.transData.transform(projected[:2]), dtype=float)


def _place_figure_text(
    fig, display_xy, text, ha, va, rotation=0.0, fontsize=8, fontweight="normal"
) -> None:
    fx, fy = fig.transFigure.inverted().transform(display_xy)
    fig.text(
        fx,
        fy,
        text,
        ha=ha,
        va=va,
        rotation=rotation,
        rotation_mode="anchor",
        fontsize=fontsize,
        fontweight=fontweight,
        color="#111111",
    )


def place_3d_ticklabels(fig, ax) -> None:
    """Place 2^k labels at exponent steps of 2 outside the 3D axes."""
    fig.canvas.draw()
    px = fig.dpi / 72.0
    tick_points = {
        "x": [(float(i), -0.6, -0.6) for i in AXIS3D_IDX],
        "y": [(14.6, float(i), -0.6) for i in AXIS3D_IDX],
        "z": [(14.6, 14.6, float(i)) for i in AXIS3D_IDX],
    }
    outward_points = {
        "x": [(float(i), -1.8, -1.8) for i in AXIS3D_IDX],
        "y": [(15.8, float(i), -1.8) for i in AXIS3D_IDX],
        "z": [(16.2, 16.2, float(i)) for i in AXIS3D_IDX],
    }
    names = {"x": "M", "y": "N", "z": "K"}
    for axis_name in ("x", "y", "z"):
        displays = []
        directions = []
        for tick_xyz, out_xyz in zip(tick_points[axis_name], outward_points[axis_name]):
            tick_xy = _display_point(ax, tick_xyz)
            out_xy = _display_point(ax, out_xyz)
            direction = out_xy - tick_xy
            direction = direction / np.linalg.norm(direction)
            displays.append(tick_xy)
            directions.append(direction)
        for index, (tick_xy, direction) in enumerate(zip(displays, directions)):
            label = POW_LABELS[AXIS3D_IDX[index]]
            if axis_name == "z":
                label_xy = tick_xy + direction * 12.0 * px
                _place_figure_text(fig, label_xy, label, "left", "center", 0.0)
                continue
            if axis_name == "y":
                label_xy = tick_xy + direction * 14.0 * px
                _place_figure_text(fig, label_xy, label, "left", "center", 0.0)
                continue
            label_xy = tick_xy + np.array([0.0, -13.0]) * px
            _place_figure_text(fig, label_xy, label, "center", "top", 0.0)
        mid = 0.5 * (displays[0] + displays[-1])
        mean_dir = np.mean(directions, axis=0)
        mean_dir = mean_dir / np.linalg.norm(mean_dir)
        if axis_name == "z":
            name_xy = displays[-1] + np.array([14.0, 16.0]) * px
            _place_figure_text(
                fig, name_xy, names[axis_name], "left", "bottom", 0.0, 11, "bold"
            )
        elif axis_name == "y":
            name_xy = mid + mean_dir * 36.0 * px
            _place_figure_text(
                fig, name_xy, names[axis_name], "left", "center", 0.0, 11, "bold"
            )
        else:
            name_xy = mid + np.array([0.0, -34.0]) * px
            _place_figure_text(
                fig, name_xy, names[axis_name], "center", "top", 0.0, 11, "bold"
            )


def cube_bounds(ax) -> tuple[float, float, float, float]:
    points = []
    for x in ax.get_xlim():
        for y in ax.get_ylim():
            for z in ax.get_zlim():
                points.append(_display_point(ax, (x, y, z)))
    stacked = np.asarray(points, dtype=float)
    return (
        float(stacked[:, 0].min()),
        float(stacked[:, 1].min()),
        float(stacked[:, 0].max()),
        float(stacked[:, 1].max()),
    )


def align_cube_to_panels(fig, ax3d, ax_b, ax_c) -> None:
    """Scale and shift the 3D axes until the cube edges match the 2D panel square."""
    fig.canvas.draw()
    target = (
        ax_c.get_window_extent().x0,
        ax_b.get_window_extent().y0,
        ax_c.get_window_extent().x1,
        ax_b.get_window_extent().y1,
    )
    fig_px_w = fig.get_figwidth() * fig.dpi
    fig_px_h = fig.get_figheight() * fig.dpi
    for _ in range(12):
        fig.canvas.draw()
        x0, y0, x1, y1 = cube_bounds(ax3d)
        scale = 0.5 * (
            (target[2] - target[0]) / (x1 - x0) + (target[3] - target[1]) / (y1 - y0)
        )
        pos = ax3d.get_position()
        new_w = pos.width * scale
        new_h = pos.height * scale
        cx = pos.x0 + 0.5 * pos.width
        cy = pos.y0 + 0.5 * pos.height
        ax3d.set_position([cx - 0.5 * new_w, cy - 0.5 * new_h, new_w, new_h])
        fig.canvas.draw()
        x0, y0, x1, y1 = cube_bounds(ax3d)
        dx = (0.5 * (target[0] + target[2]) - 0.5 * (x0 + x1)) / fig_px_w
        dy = (0.5 * (target[1] + target[3]) - 0.5 * (y0 + y1)) / fig_px_h
        pos = ax3d.get_position()
        ax3d.set_position([pos.x0 + dx, pos.y0 + dy, pos.width, pos.height])
    fig.canvas.draw()
    bounds = cube_bounds(ax3d)
    print(
        "cube-panel delta pt",
        [
            round((bounds[i] - target[i]) * 72.0 / fig.dpi, 2)
            for i in range(4)
        ],
    )


def place_panel_titles(fig, ax_b, ax_c, ax_d) -> None:
    """Align panel titles on shared baselines after the 3D axes are drawn."""
    fig.canvas.draw()
    y_top = ax_b.get_position().y1 + 0.012
    y_bottom = ax_c.get_position().y1 + 0.010
    titles = (
        (ax_c.get_position().x0, y_top, "(a)  (M, N, K) volume"),
        (ax_b.get_position().x0, y_top, "(b)  K = 4096"),
        (ax_c.get_position().x0, y_bottom, "(c)  M = 1"),
        (ax_d.get_position().x0, y_bottom, "(d)  N = 4096"),
    )
    for x, y, text in titles:
        fig.text(
            x,
            y,
            text,
            ha="left",
            va="bottom",
            fontsize=11,
            fontweight="bold",
            color="#111111",
        )


def render(rows: list[dict[str, str]], field: str, out_stem: Path, cbar_label: str) -> None:
    table = lookup(rows, field)
    m = np.array([int(r["m"]) for r in rows], dtype=float)
    n = np.array([int(r["n"]) for r in rows], dtype=float)
    k = np.array([int(r["k"]) for r in rows], dtype=float)
    pct = np.array([float(r[field]) for r in rows], dtype=float)

    mpl.rcParams.update(
        {
            "font.family": "Times New Roman",
            "font.size": 8,
            "axes.labelsize": 8,
            "axes.titlesize": 8,
            "xtick.labelsize": 6.5,
            "ytick.labelsize": 6.5,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "mathtext.fontset": "custom",
            "mathtext.rm": "Times New Roman",
            "mathtext.it": "Times New Roman:italic",
            "mathtext.bf": "Times New Roman:bold",
            "text.color": "#111111",
            "axes.labelcolor": "#111111",
            "xtick.color": "#111111",
            "ytick.color": "#111111",
        }
    )

    cmap = make_cmap()
    norm = TwoSlopeNorm(vmin=VMIN, vcenter=VCENTER, vmax=VMAX)
    norm.clip = True

    fig_w, fig_h = 7.15, 7.38
    side = 2.52
    left = 0.60
    bottom = 1.04
    gutter_x = 1.10
    gutter_y = 0.84
    panel_w = side / fig_w
    panel_h = side / fig_h
    fig = plt.figure(figsize=(fig_w, fig_h))
    ax_c = fig.add_axes([left / fig_w, bottom / fig_h, panel_w, panel_h])
    ax_d = fig.add_axes(
        [(left + side + gutter_x) / fig_w, bottom / fig_h, panel_w, panel_h]
    )
    ax_b = fig.add_axes(
        [
            (left + side + gutter_x) / fig_w,
            (bottom + side + gutter_y) / fig_h,
            panel_w,
            panel_h,
        ]
    )
    ax3d = fig.add_axes(
        [left / fig_w, (bottom + side + gutter_y) / fig_h, panel_w, panel_h],
        projection="3d",
    )

    elev = np.deg2rad(ELEV)
    azim = np.deg2rad(AZIM)
    x = np.log2(m)
    y = np.log2(n)
    z = np.log2(k)
    depth = (
        x * np.cos(elev) * np.cos(azim)
        + y * np.cos(elev) * np.sin(azim)
        + z * np.sin(elev)
    )
    order = np.argsort(depth)
    sc = ax3d.scatter(
        x[order],
        y[order],
        z[order],
        c=pct[order],
        cmap=cmap,
        norm=norm,
        s=13,
        marker="o",
        linewidths=0,
        depthshade=False,
        alpha=1.0,
    )
    style_3d(ax3d)
    draw_slice_frames(ax3d)

    mesh = draw_heatmap(
        ax_b, slice_mn(table, 4096), "N", "M", "", cmap, norm, SLICE_STYLE["b"]["color"]
    )
    draw_heatmap(
        ax_c, slice_nk(table, 1), "N", "K", "", cmap, norm, SLICE_STYLE["c"]["color"]
    )
    draw_heatmap(
        ax_d, slice_mk(table, 4096), "K", "M", "", cmap, norm, SLICE_STYLE["d"]["color"]
    )

    cax = fig.add_axes([0.25, 0.048, 0.50, 0.015])
    cbar = fig.colorbar(mesh, cax=cax, orientation="horizontal", extend="max")
    cbar.set_label(cbar_label, fontsize=8)
    cbar.ax.tick_params(labelsize=7, length=2.2, width=0.5)
    cbar.outline.set_linewidth(0.6)
    cbar.set_ticks([0, 25, 50, 75, 100, 125, 150, 175, 200])

    align_cube_to_panels(fig, ax3d, ax_b, ax_c)
    place_3d_ticklabels(fig, ax3d)
    place_panel_titles(fig, ax_b, ax_c, ax_d)
    fig.savefig(str(out_stem) + ".pdf")
    fig.savefig(str(out_stem) + ".svg")
    fig.savefig(str(out_stem) + ".png", dpi=300)
    print(f"wrote {out_stem}.pdf")
    plt.close(fig)
    _ = sc


def main() -> None:
    rows = load_rows(CSV_PATH)
    render(
        rows,
        "pct_row",
        OUT_DIR / "MpGEMM versus Accelerate over the (M,N,K) volume, Apple M4",
        "MpGEMM throughput / Accelerate (%)",
    )
    render(
        rows,
        "pct_folda",
        OUT_DIR / "FOLDA versus Accelerate over the (M,N,K) volume, Apple M4",
        "FOLDA throughput / Accelerate (%)",
    )


if __name__ == "__main__":
    main()
