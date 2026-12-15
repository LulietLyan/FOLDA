"""Vector plot of the independent M4 probe cohort."""
import csv
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plot


def main(root):
    with (root / "policies.csv").open(encoding="utf-8") as source:
        data = [row for row in csv.DictReader(source) if row["batch"] == "shearProbe"]
    with (root / "summary.csv").open(encoding="utf-8") as source:
        results = {row["case"]: row for row in csv.DictReader(source) if row["batch"] == "shearProbe"}
    plot.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7.0, "pdf.fonttype": 42,
                          "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": .55,
                          "xtick.major.size": 2.2, "ytick.major.size": 2.2})
    figure, (left, right) = plot.subplots(1, 2, figsize=(7.1, 2.25), gridspec_kw={"width_ratios": [1, 1.5]})
    for axis in (left, right):
        axis.set_axisbelow(True)
        axis.grid(axis="x", color="#e2e6e9", lw=.6)
        axis.spines["left"].set_visible(False)
        axis.tick_params(axis="y", length=0)
        axis.invert_yaxis()
    wrong = [sum(int(row["wrong"]) for row in data if row["policy"] == policy)
             for policy in ("fast", "probe_direct", "separate", "probe")]
    left.set_title("(a)  Errors after calibration", loc="left", fontsize=8, weight="bold")
    left.barh(range(4), wrong, height=.6, color=["#788796", "#788796", "#788796", "#006989"])
    for index, value in enumerate(wrong):
        left.text(value+1.6, index, str(value), va="center")
    left.set_yticks(range(4), ["Direct", "Probes", "Separate bounds", "Both"])
    left.set_xlim(0, 67)
    left.set_xlabel("Failed choices out of 190")
    right.set_title("(b)  Complete forward latency", loc="left", fontsize=8, weight="bold")
    names = ["repeat", "fresh", "merge", "odd", "offset", "short"]
    for offset, field, color, label in [(-.19, "mixed", "#788796", "Mixed"), (0, "paired", "#006989", "Paired"),
                                       (.19, "best_fixed_us", "#c05d23", "Best fixed")]:
        right.barh([index + offset for index in range(len(names))], [float(results[key][field]) for key in names],
                   height=.18, color=color, label=label)
    right.set_yticks(range(len(names)), [name.title() for name in names])
    right.set_xlim(0, 12)
    right.set_xlabel("Time per request (µs)")
    figure.legend(ncol=3, frameon=False, loc="lower center", bbox_to_anchor=(.64, -.02))
    figure.subplots_adjust(left=.14, right=.972, bottom=.28, top=.862, wspace=.42)
    figure.savefig(root / "conditioning.pdf", metadata={"CreationDate": None, "ModDate": None})


if __name__ == "__main__":
    main(Path(sys.argv[1]))
