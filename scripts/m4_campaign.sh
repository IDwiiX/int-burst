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
#
# Milestone 5 (data/m5-prereg.md) records with this same procedure under
# another prefix, CAMPAIGN (default m4), and the seeds must then be given:
#   sudo CAMPAIGN=m5  scripts/m4_campaign.sh 201 220    campaign A, after "make run"
#   sudo CAMPAIGN=m5b-cal2 scripts/m4_campaign.sh 200 200   seed 200, after "make run-egress"
#                                                          (the first attempt, m5b, failed: Amendment 3)
#   sudo CAMPAIGN=m5b scripts/m4_campaign.sh 231 250    campaign B, after "make run-egress"
# Which program the switches run is decided by the make target, not here;
# analysis/m5/score.py refuses runs recorded by the wrong one.
#
# First the clock gate (Amendment 3 of data/m5-prereg.md; scripts/clock_gate.py):
# BMv2 stamps packets with CLOCK_REALTIME, the rest of the testbed with
# CLOCK_MONOTONIC. Both time syncs must be paused (sudo timedatectl set-ntp
# false; 0 in /sys/module/hv_utils/parameters/timesync_implicit), then
# realtime - monotonic must not change by more than 1 ms for 10 minutes. If the
# gate fails, nothing is recorded (exit 4). Its result: data/<CAMPAIGN>-clockgate-<time>.txt, .tsv.
set -u
cd "$(dirname "$0")/.."

CAMPAIGN=${CAMPAIGN:-m4}
if [ "$CAMPAIGN" != m4 ] && [ $# -lt 2 ]; then
    echo "usage: sudo CAMPAIGN=$CAMPAIGN scripts/m4_campaign.sh FIRST_SEED LAST_SEED" >&2
    exit 2
fi
FIRST=${1:-101}
LAST=${2:-130}
DUR=90
GEN=${GEN:-scripts/gen_dataset.sh}        # replaced by a stand-in in tests/test_m4_campaign.py
GATE=${GATE:-scripts/clock_gate.py}       # likewise

n=$(( (LAST - FIRST + 1) * 2 ))
echo "m4_campaign.sh: campaign $CAMPAIGN, seeds $FIRST-$LAST, $n runs of $DUR s, about $(( n * (DUR + 8) / 60 )) min if none exists yet, after a 10-min clock gate"
gate_out=data/$CAMPAIGN-clockgate-$(date +%Y%m%dT%H%M%S)
"$GATE" gate --out "$gate_out"
rc=$?
[ -z "${SUDO_USER:-}" ] || chown "$SUDO_USER": "$gate_out".* 2>/dev/null || true
if [ $rc -ne 0 ]; then
    echo "m4_campaign.sh: the clock gate failed (see $gate_out.txt); nothing recorded" >&2
    exit 4
fi
for seed in $(seq "$FIRST" "$LAST"); do
    if (( seed % 2 )); then order="fifo prio"; else order="prio fifo"; fi
    for mode in $order; do
        MODE=$mode DUR=$DUR PREFIX=$CAMPAIGN-$mode- "$GEN" 1 "$seed"
        rc=$?
        if [ $rc -ne 0 ]; then
            echo "m4_campaign.sh: $mode, seed $seed: gen_dataset.sh exited with $rc, stopping" >&2
            exit $rc
        fi
    done
done
if [ "$CAMPAIGN" = m4 ]; then
    echo "m4_campaign.sh: done. next: .venv/bin/python analysis/m4/seed_split.py"
else
    echo "m4_campaign.sh: done. next: .venv/bin/python analysis/m5/score.py (see data/m5-prereg.md)"
fi
