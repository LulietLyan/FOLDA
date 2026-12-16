"""Run every unit-test suite in isolation, then replay the public measurements."""
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def main():
    suites = [ROOT / "compiler"]
    suites.extend(sorted({p.parent for p in (ROOT / "benchmarks").glob("*/test_*.py")}))
    for suite in suites:
        print(f"Testing {suite.relative_to(ROOT)}", flush=True)
        subprocess.run([sys.executable, "-B", "-m", "unittest", "discover",
                        "-s", str(suite), "-p", "test_*.py"], cwd=ROOT, check=True)
    subprocess.run([sys.executable, "-B", "results/verify.py"], cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
