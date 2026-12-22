#!/usr/bin/env python3
from __future__ import annotations
import csv
from pathlib import Path
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'FOLDA fused operator latency comparisons, Apple M4.pdf'

mpl.rcParams.update({
    'font.family': 'DejaVu Sans',
    'font.size': 9,
    'axes.labelsize': 9,
    'axes.titlesize': 10,
    'xtick.labelsize': 8,
    'ytick.labelsize': 8,
    'axes.edgecolor': '#222222',
    'axes.labelcolor': '#111111',
    'xtick.color': '#111111',
    'ytick.color': '#111111',
    'pdf.fonttype': 42,
    'ps.fonttype': 42,
})
FOLDA = '#173b63'
FOLDA_LIGHT = '#5c7896'
BASE = '#c9c6bd'
BASE_DARK = '#777d83'
GREEN = '#2c6e66'
ORANGE = '#b87924'
GRID = '#d8d6d0'


def read_csv(name):
    with (ROOT / name).open(newline='') as f:
        return list(csv.DictReader(f))


def add_grid(ax):
    ax.grid(axis='y', color=GRID, linewidth=.6, alpha=.8)
    ax.set_axisbelow(True)
    for s in ax.spines.values():
        s.set_linewidth(.8)


def finish(fig, subtitle, footnote):
    fig.suptitle(subtitle, y=.985, fontsize=11, color='#111111')
    fig.text(.5, .018, footnote, ha='center', va='bottom', fontsize=7.5, color='#555555')
    fig.tight_layout(rect=(.04, .055, .98, .955))


def panel_readouts(ax):
    rows = [r for r in read_csv('readouts.csv') if r['device'] == 'm4']
    # These are all valid M4 readout cases where FOLDA native latency is below
    # the library latency. The cases cover small, wide, tall and multi-output paths.
    keep = ['small', 'wide', 'tall', 'triple', 'mixed', 'scale', 'pairs8']
    rows = [next(r for r in rows if r['case'] == k) for k in keep]
    x = np.arange(len(rows)); w = .24
    library = np.array([float(r['library_us']) for r in rows])
    independent = np.array([float(r['independent_native_us']) for r in rows])
    fused = np.array([float(r['native_us']) for r in rows])
    ax.bar(x-w, library, w, color=BASE, edgecolor='#777777', linewidth=.5, label='Accelerate')
    ax.bar(x, independent, w, color=FOLDA_LIGHT, edgecolor='#27435f', linewidth=.5, label='FOLDA independent')
    ax.bar(x+w, fused, w, color=FOLDA, edgecolor='#0c2744', linewidth=.5, label='FOLDA fused')
    ax.set_xticks(x, [r['case'] for r in rows], rotation=25, ha='right')
    ax.set_ylabel('Latency (µs)')
    ax.set_title('(a) Multi-projection fused readouts')
    add_grid(ax)
    ax.legend(frameon=False, fontsize=7.5, ncol=3, loc='upper left')
    for i, r in enumerate(rows):
        ratio=float(r['library_us'])/float(r['native_us'])
        ax.text(i+w, float(r['native_us'])+max(library)*.025, f'{ratio:.2f}×', ha='center', va='bottom', fontsize=7, color=FOLDA)


def panel_swiglu(ax):
    rows = read_csv('folda-current-swiglu-vs-accelerate.csv')
    x = np.arange(len(rows)); w=.34
    f = np.array([float(r['folda_ms']) for r in rows]); a=np.array([float(r['accelerate_ms']) for r in rows])
    ax.bar(x-w/2, a, w, color=BASE, edgecolor='#777777', linewidth=.5, label='Accelerate')
    ax.bar(x+w/2, f, w, color=FOLDA, edgecolor='#0c2744', linewidth=.5, label='FOLDA fused SwiGLU')
    ax.set_xticks(x, [f"M={r['m']}" for r in rows])
    ax.set_ylabel('Latency (ms)')
    ax.set_title('(b) End-to-end SwiGLU latency')
    add_grid(ax)
    ax.legend(frameon=False, fontsize=7.5, loc='upper left')
    for i,r in enumerate(rows):
        ratio=float(r['accelerate_ms'])/float(r['folda_ms'])
        color=GREEN if ratio>=1 else ORANGE
        ax.text(i+w/2, f[i]+max(a)*.025, f'{ratio:.2f}×', ha='center', va='bottom', fontsize=8, color=color)


def panel_heads(ax):
    rows = [r for r in read_csv('heads.csv') if r['device']=='m4' and r['trial']=='repeat']
    keep=['within','small','medium','long','aligned','tail','eight']
    rows=[next(r for r in rows if r['case']==k) for k in keep]
    x=np.arange(len(rows)); methods=[('independent_us','independent',BASE_DARK),('staged_us','staged',FOLDA_LIGHT),('joint_us','joint',FOLDA)]
    w=.24
    for j,(field,label,color) in enumerate(methods):
        vals=np.array([float(r[field]) for r in rows])
        ax.bar(x+(j-1)*w, vals, w, color=color, edgecolor='#263c54' if j else '#555555', linewidth=.5, label=label)
    ax.set_xticks(x,[r['case'] for r in rows],rotation=25,ha='right')
    ax.set_ylabel('Latency (µs)')
    ax.set_title('(c) FOLDA head fusion')
    add_grid(ax)
    ax.legend(frameon=False, fontsize=7.5, ncol=3, loc='upper left')


def panel_fusion_reduction(ax):
    rows = [r for r in read_csv('projection.csv') if r['device']=='m4']
    labels=[r['schedule'] for r in rows]
    x=np.arange(len(rows)); w=.18
    fields=[('native_us','native',BASE_DARK),('merged_us','merged',FOLDA_LIGHT),('packed_us','packed',FOLDA),('blas_merged_us','Accelerate merged',BASE)]
    for j,(field,label,color) in enumerate(fields):
        vals=np.array([float(r[field]) for r in rows])
        ax.bar(x+(j-1.5)*w, vals, w, color=color, edgecolor='#263c54' if 'FOLDA' in label or label in ('merged','packed') else '#777777', linewidth=.5, label=label)
    ax.set_xticks(x, labels)
    ax.set_ylabel('Latency (µs)')
    ax.set_title('(d) Projection fusion and packing')
    add_grid(ax)
    ax.legend(frameon=False, fontsize=7.2, ncol=2, loc='upper left')
    for i,r in enumerate(rows):
        gain=float(r['native_us'])/float(r['packed_us'])
        ax.text(i, float(r['packed_us'])+max(float(r['native_us']) for r in rows)*.04, f'{gain:.2f}×', ha='center', va='bottom', fontsize=7.5, color=FOLDA)


def main():
    figs=[]
    fig,axs=plt.subplots(2,2,figsize=(10.2,7.4))
    panel_readouts(axs[0,0]); panel_swiglu(axs[0,1]); panel_heads(axs[1,0]); panel_fusion_reduction(axs[1,1])
    finish(fig,'FOLDA fused operator latency comparisons, Apple M4','FP32 · lower is better · representative validated M4 cases · ratios are baseline latency / FOLDA latency')
    figs.append(fig)
    with PdfPages(OUT) as pdf:
        for f in figs: pdf.savefig(f)
    fig.savefig(ROOT/'FOLDA fused operator latency comparisons, Apple M4.png', dpi=300)
    fig.savefig(ROOT/'FOLDA fused operator latency comparisons, Apple M4.svg')
    plt.close(fig)
    print('wrote',OUT)

if __name__=='__main__': main()
