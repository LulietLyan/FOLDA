#!/usr/bin/env bash
set -eo pipefail
umask 077
sed -e 's/0 2513 2557 2591 2657 2693/4039 4073 4091 4133 4177 4201 4253 4283 4327 4357 4391/' -e 's/screen.py "\$seed"/factors.py "$seed"/' run.sh > run_factors.sh
bash run_factors.sh
