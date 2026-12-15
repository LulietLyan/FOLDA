#!/usr/bin/env bash
set -eo pipefail
umask 077
sed -e 's/0 2513 2557 2591 2657 2693/2801 2861 2909 2957 3011/' -e 's/screen.py "\$seed"/range.py "$seed"/' run.sh > run_range.sh
bash run_range.sh
