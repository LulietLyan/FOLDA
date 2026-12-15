"""Generate the compact vector figure from archived per-seed measurements."""
import json
from pathlib import Path
from statistics import median
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plot
from matplotlib.ticker import NullLocator

from summarize import measure, read


def interval(axis, position, values, color, marker, center=None):
    axis.plot([position] * len(values), values, ".", color=color, markersize=2, alpha=0.35)
    axis.plot(position, median(values) if center is None else center, marker, markersize=4.3, color=color, markeredgewidth=0.5,
              markeredgecolor="white")


def render(root):
    plot.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7, "pdf.fonttype": 42,
                          "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": .55,
                          "xtick.major.size": 2.2, "ytick.major.size": 2.2})
    figure, axes = plot.subplots(1, 3, figsize=(7.15, 2.28), gridspec_kw={"width_ratios": [1.35, 1, 1]})
    speed, error, order = axes
    for axis, title in zip(axes, ("(a)  Forward speedup", "(b)  Cancellation error", "(c)  Slot order")):
        axis.set_title(title, loc="left", fontsize=8, weight="bold", pad=6)
        axis.set_axisbelow(True)
        axis.grid(axis="y", color="#dde3e6", linewidth=.5)
    graphs = ["chain", "norm", "cross", "branch", "narrow"]
    for machine, label, color, marker, shift in (("M4", "Apple M4", "#006989", "o", -.12),
                                                 ("Linux", "Shenchao", "#bf561a", "s", .12)):
        speed.plot([], [], marker, color=color, markersize=4, label=label)
        group = read(root / ("forms" + machine))
        for index, graph in enumerate(graphs):
            records = group[graph]
            candidates = [key for key, item in records[0]["methods"].items()
                          if "plan" in item and not item["plan"]["prepare"]]
            baseline = min(candidates, key=lambda key: median(measure(records, key, 2)))
            automatic = records[0]["auto"]
            values = [base / selected for base, selected in
                      zip(measure(records, baseline, 2), measure(records, automatic, 2))]
            interval(speed, index + shift, values, color, marker,
                     median(measure(records, baseline, 2)) / median(measure(records, automatic, 2)))
        stress = (root / ("stress" + machine) / "stress.jsonl").read_text().splitlines()
        for index, method in enumerate(("direct", "contract", "qr")):
            values = [max(json.loads(line)["methods"][method]["errors"]) for line in stress]
            interval(error, index + shift, values, color, marker)
        orders = read(root / ("repeat" + machine), (887, 991, 1013, 1213, 1231))
        for index, width in enumerate((1024, 1536, 2048)):
            records = orders[f"order-32-{width}"]
            values = [ring / burst for ring, burst in
                      zip(measure(records, "ring", 4), measure(records, "burst", 4))]
            interval(order, index + shift, values, color, marker,
                     median(measure(records, "ring", 4)) / median(measure(records, "burst", 4)))
    speed.set_xticks(range(5), ["Chain", "RMS", "Cross", "ReLU", "Thin"])
    speed.set_yscale("log")
    speed.set_ylim(.66, 62)
    speed.set_yticks([1, 2, 5, 10, 20, 40], ["1", "2", "5", "10", "20", "40"])
    speed.set_ylabel("Library / selected")
    error.set_xticks(range(3), ["Direct", "Gram", "QR"])
    error.set_yscale("log")
    error.set_yticks([1.e-8, 1.e-6, 1.e-4, 1.e-2, 1.])
    error.set_ylabel("Max. absolute error")
    order.set_xticks(range(3), ["1024", "1536", "2048"])
    order.set_xlabel("Hidden width")
    order.set_ylabel("Ring / burst time")
    for axis, bound in zip(axes, (1, 1.e-4, 1)):
        axis.axhline(bound, color="#444444", linestyle="--", linewidth=.65)
        axis.yaxis.set_minor_locator(NullLocator())
        axis.margins(x=.12)
    figure.legend(loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(.5, -.01))
    figure.subplots_adjust(left=.063, right=.985, bottom=.28, top=.86, wspace=.54)
    figure.savefig(root / "forms.pdf", metadata={"CreationDate": None, "ModDate": None})


if __name__ == "__main__":
    render(Path(sys.argv[1]))
