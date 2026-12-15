#!/usr/bin/env bash
set -eo pipefail
umask 077
sed -e 's/0 2513 2557 2591 2657 2693/{6101..6119}/' -e 's/screen.py "\$seed"/probe.py "$seed"/' run.sh > run_probe.sh
bash run_probe.sh
