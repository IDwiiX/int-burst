#!/bin/bash
# Milestone 4 campaign (SPEC.md, "Data"): seeds 101-130, 90 s each, in both
# transports, 60 runs written as data/m4-fifo-<seed>.* and data/m4-prio-<seed>.*.
# Mininet must be up (make run), with nothing else busy on the machine.
#   sudo scripts/m4_campaign.sh [FIRST_SEED [LAST_SEED]]
# The two runs of a seed are recorded back to back, so slow drift of the
# machine does not line up with the transport; odd seeds record fifo first,
# even seeds prio first. Each run is one call of scripts/gen_dataset.sh, which
# sets the queues, reads the mode back and skips runs that already exist: after
# an interruption, run the same command again. A run that fails check_csv is
# recorded and the campaign goes on (analysis/m4/seed_split.py then excludes
# the seed); anything else gen_dataset.sh reports (mode read-back mismatch,
# missing build, Ctrl-C) stops the campaign.
set -u
cd "$(dirname "$0")/.."

FIRST=${1:-101}
LAST=${2:-130}
DUR=90
GEN=${GEN:-scripts/gen_dataset.sh}        # replaced by a stand-in in tests/test_m4_campaign.py

n=$(( (LAST - FIRST + 1) * 2 ))
echo "m4_campaign.sh: seeds $FIRST-$LAST, $n runs of $DUR s, about $(( n * (DUR + 8) / 60 )) min if none exists yet"
for seed in $(seq "$FIRST" "$LAST"); do
    if (( seed % 2 )); then order="fifo prio"; else order="prio fifo"; fi
    for mode in $order; do
        MODE=$mode DUR=$DUR PREFIX=m4-$mode- "$GEN" 1 "$seed"
        rc=$?
        if [ $rc -ne 0 ]; then
            echo "m4_campaign.sh: $mode, seed $seed: gen_dataset.sh exited with $rc, stopping" >&2
            exit $rc
        fi
    done
done
echo "m4_campaign.sh: done. next: .venv/bin/python analysis/m4/seed_split.py"
