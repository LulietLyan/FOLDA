#!/usr/bin/env python3
"""Recompute the Apple M4 GEMM volume summary from the archived CSV."""

from __future__ import annotations

import csv
import math
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CSV_PATH = ROOT / "results" / "gemm" / "steady_volume.csv"


def geomean(values: list[float]) -> float:
    return math.exp(sum(math.log(v) for v in values) / len(values))


def median(values: list[float]) -> float:
    return float(statistics.median(values))


def report(title: str, rows: list[dict[str, str]]) -> None:
    folda = [float(r["pct_folda"]) for r in rows]
    mpgemm = [float(r["pct_row"]) for r in rows]
    print(title)
    print(f"  n = {len(rows)}")
    print(
        f"  FOLDA   geomean={geomean(folda):.2f}%  median={median(folda):.2f}%  "
        f">=100 {sum(v >= 100 for v in folda)}/{len(folda)}"
    )
    print(
        f"  MpGEMM  geomean={geomean(mpgemm):.2f}%  median={median(mpgemm):.2f}%  "
        f">=100 {sum(v >= 100 for v in mpgemm)}/{len(mpgemm)}"
    )
    print(
        "  FOLDA/MpGEMM geomean="
        f"{100.0 * geomean([f / m for f, m in zip(folda, mpgemm)]):.2f}%"
    )


def main() -> None:
    with CSV_PATH.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != 15 ** 3:
        raise SystemExit(f"expected 3375 rows, found {len(rows)}")
    if any(r.get("status") != "ok" for r in rows):
        raise SystemExit("incomplete volume scan")
    if any(int(r["ok_row"]) != 1 or int(r["ok_folda"]) != 1 for r in rows):
        raise SystemExit("correctness failure in volume scan")

    report("full volume", rows)
    report(
        "model-relevant N,K >= 256",
        [r for r in rows if int(r["n"]) >= 256 and int(r["k"]) >= 256],
    )
    report(
        "tiny max(M,N,K) <= 32",
        [r for r in rows if max(int(r["m"]), int(r["n"]), int(r["k"])) <= 32],
    )


if __name__ == "__main__":
    main()
