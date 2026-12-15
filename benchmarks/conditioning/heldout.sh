#!/usr/bin/env bash
set -eo pipefail
umask 077
sed -e 's/0 2513 2557 2591 2657 2693/3511 3533 3571 3613 3631 3671 3691 3727 3761 3793 3821/' -e 's/screen.py "\$seed"/heldout.py "$seed"/' run.sh > run_heldout.sh
bash run_heldout.sh
