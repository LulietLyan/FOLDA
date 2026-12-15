#!/usr/bin/env bash
set -eo pipefail
umask 077
sed -e 's/0 2513 2557 2591 2657 2693/{5003..5019}/' -e 's/screen.py "\$seed"/validate.py "$seed"/' run.sh > run_validate.sh
bash run_validate.sh
