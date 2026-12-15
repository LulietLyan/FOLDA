#!/usr/bin/env bash
set -eo pipefail
umask 077
sed 's/bench.py "\$seed"/diagnose.py "$seed"/' run.sh > build.sh
bash build.sh
