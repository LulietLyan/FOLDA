#!/usr/bin/env bash
set -eo pipefail
umask 077
sed -e 's/319 442 589 631 787/887 991 1013 1213 1231/' -e 's/bench.py "\$seed"/stress.py "$seed"/' -e 's/-S bridge.cpp/-S batch.cpp/' run.sh > build.sh
bash build.sh
