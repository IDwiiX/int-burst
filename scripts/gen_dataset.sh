#!/bin/bash
# Generate N seeded runs end to end: collector (h2) + sink (h22) + on/off UDP
# background (h11) + INT probes (h1). Mininet must be up (make run).
#   sudo scripts/gen_dataset.sh N [FIRST_SEED]
#   sudo DUR=30 PREFIX=try scripts/gen_dataset.sh 1        # quick trial
# Run i uses seed FIRST_SEED+i-1 (default 1) for its burst schedule and is
# written as data/<PREFIX><seed, 3 digits>.* (default data/ds001.*):
#   .csv .meta     collector (.collector.log has its stderr: attach mode, counters)
#   .sent          probe sender      .sched .bsent   background sender
#   .recv .rxb     background sink   .check          check_csv.py output
#   .run           key=value record: seed, rates, CPUs, git commit, check_csv=pass|fail
# Existing runs are skipped unless OVERWRITE=1. A failed run is recorded and
# the next one starts; analysis/split.py excludes runs without check_csv=pass.
#
# The workload has no defaults here: set PROBE_RATE, SHAPE_RATE, DEPTH and the
# BG_* / ON_* / OFF_MEAN background parameters in config/testbed.env or in the
# environment. The background is udp_burst.py's multi-flow mode.
set -Eeuo pipefail
trap 'rc=$?; echo "gen_dataset.sh: line $LINENO: \"$BASH_COMMAND\" failed (exit $rc), stopping" >&2' ERR
REPO=$(cd "$(dirname "$0")/.." && pwd)
cd "$REPO"

N=${1:?usage: sudo scripts/gen_dataset.sh N [FIRST_SEED]}
FIRST_SEED=${2:-1}
if [ -f config/testbed.env ]; then
    # shellcheck disable=SC1091
    . config/testbed.env
fi
missing=""
for v in PROBE_RATE SHAPE_RATE DEPTH BG_FLOWS BG_RATE_MIN BG_RATE_MAX ON_MEDIAN ON_SIGMA \
         ON_MIN ON_MAX OFF_MEAN; do
    [ -n "${!v:-}" ] || missing="$missing $v"
done
if [ -n "$missing" ]; then
    echo "gen_dataset.sh: not set:$missing (config/testbed.env or environment)" >&2
    exit 2
fi
DUR=${DUR:-60}
PREFIX=${PREFIX:-ds}
OUT=${OUT:-data}
# Physical cores (lscpu -e): 0 = CPUs 0,1; 1 = 2,3 (s1); 2 = 4,5 (s2); 3 = 6,7.
# The two spinning senders get different physical cores, away from BMv2; the
# collector and sink (mostly blocked) take the other hyperthread of each.
PROBE_CPUS=${PROBE_CPUS:-6}
BURST_CPUS=${BURST_CPUS:-0}
COLLECTOR_CPUS=${COLLECTOR_CPUS:-1}
SINK_CPUS=${SINK_CPUS:-7}
INNS=${INNS:-scripts/inns.sh}
PY=${PY:-python3}                 # senders and sink: stdlib only
VPY=${VPY:-.venv/bin/python}      # check_csv.py: pandas

[ -x build/collector ] || { echo "gen_dataset.sh: build/collector missing, run make" >&2; exit 2; }
[ -x "$VPY" ] || { echo "gen_dataset.sh: $VPY missing, run make venv" >&2; exit 2; }
mkdir -p "$OUT"

control/shape_queue.sh "$SHAPE_RATE" "$DEPTH"
git_commit=$(git -c safe.directory="$REPO" rev-parse --short HEAD 2>/dev/null || echo unknown)
git_dirty=$(git -c safe.directory="$REPO" diff --quiet HEAD 2>/dev/null && echo 0 || echo 1)
sw_cpus() {   # affinity of the BMv2 with this device id, as taskset reports it
    local pid
    pid=$(pgrep -f "^simple_switch_grpc.*--device-id $1 " | head -1) || true
    if [ -n "$pid" ]; then taskset -cp "$pid" | awk '{print $NF}'; else echo none; fi
}

PIDS=()
stop_all() {
    for p in "${PIDS[@]}"; do kill -TERM "$p" 2>/dev/null || true; done
    for p in "${PIDS[@]}"; do wait "$p" 2>/dev/null || true; done
    PIDS=()
}
trap 'echo "interrupted, stopping run processes" >&2; stop_all; exit 130' INT TERM

# One run. No set -e in here (bash ignores it inside "if f"), so every step is checked.
run_one() {
    local name=$1 seed=$2 base=$OUT/$1 fail="" cpid spid bpid
    rm -f "$base".{csv,meta,collector.log,sent,sched,bsent,recv,rxb,check,run}

    $INNS h2 taskset -c "$COLLECTOR_CPUS" build/collector -i eth0 -o "$base.csv" \
        2>"$base.collector.log" &
    cpid=$!
    $INNS h22 taskset -c "$SINK_CPUS" $PY traffic/udp_sink.py --log "$base.recv" >/dev/null &
    spid=$!
    PIDS=("$cpid" "$spid")
    sleep 1
    if ! kill -0 "$cpid" 2>/dev/null; then
        echo "$name: collector did not start:" >&2
        cat "$base.collector.log" >&2
        stop_all
        return 1
    fi

    # Background starts 1 s before the probes and ends 1 s after them.
    $INNS h11 taskset -c "$BURST_CPUS" $PY traffic/udp_burst.py --flows "$BG_FLOWS" \
        --rate-min "$BG_RATE_MIN" --rate-max "$BG_RATE_MAX" --on-median "$ON_MEDIAN" \
        --on-sigma "$ON_SIGMA" --on-min "$ON_MIN" --on-max "$ON_MAX" --off-mean "$OFF_MEAN" \
        --seed "$seed" --duration $((DUR + 2)) \
        --log "$base.sched" --summary "$base.bsent" >/dev/null &
    bpid=$!
    PIDS+=("$bpid")
    sleep 1
    if ! $INNS h1 taskset -c "$PROBE_CPUS" $PY traffic/send_probes.py --rate "$PROBE_RATE" \
            --duration "$DUR" --log "$base.sent" >/dev/null; then
        echo "$name: probe sender failed" >&2
        fail=1
    fi
    if ! wait "$bpid"; then
        echo "$name: background sender failed" >&2
        fail=1
    fi
    sleep 0.5    # let the last probes drain through the queue
    kill -TERM "$cpid" "$spid" 2>/dev/null || true
    wait "$cpid" 2>/dev/null || true
    wait "$spid" 2>/dev/null || true
    PIDS=()

    local check=fail
    # check_csv: probe loss at a non-full queue <= 1%, total probe loss <= 10%.
    if [ -z "$fail" ] && "$VPY" analysis/check_csv.py "$base" --depth "$DEPTH" \
            >"$base.check" 2>&1; then
        check=pass
    fi
    # Loss as fractions: probes from check_csv (total, and with s1's queue not
    # full at enqueue), background from sender vs sink.
    local probe_loss probe_loss_nf bg_loss
    probe_loss=$(sed -n 's/.*probe loss total=\([0-9.]*\).*/\1/p' "$base.check" 2>/dev/null)
    probe_loss_nf=$(sed -n 's/.*not_full=\([0-9.]*\).*/\1/p' "$base.check" 2>/dev/null)
    bg_loss=$(awk -F= 'FNR==NR && $1=="sent"{s=$2} FNR!=NR && $1=="unique"{u=$2}
        END{if (s>0 && u!="") printf "%.4f", (s-u)/s; else print "unknown"}' \
        "$base.bsent" "$base.recv" 2>/dev/null || echo unknown)
    cat >"$base.run" <<EOF
run=$name
seed=$seed
probe_rate=$PROBE_RATE
shape_rate=$SHAPE_RATE
depth=$DEPTH
bg_flows=$BG_FLOWS
bg_rate_min=$BG_RATE_MIN
bg_rate_max=$BG_RATE_MAX
on_median=$ON_MEDIAN
on_sigma=$ON_SIGMA
on_min=$ON_MIN
on_max=$ON_MAX
off_mean=$OFF_MEAN
duration_s=$DUR
s1_cpus=$(sw_cpus 0)
s2_cpus=$(sw_cpus 1)
collector_cpus=$COLLECTOR_CPUS
sink_cpus=$SINK_CPUS
probe_cpus=$PROBE_CPUS
burst_cpus=$BURST_CPUS
git_commit=$git_commit
git_dirty=$git_dirty
t_end_real=$(date -Is)
probe_loss=${probe_loss:-unknown}
probe_loss_not_full=${probe_loss_nf:-unknown}
bg_loss=$bg_loss
check_csv=$check
EOF
    if [ -n "${SUDO_USER:-}" ]; then
        chown "$SUDO_USER": "$base".* 2>/dev/null || true
    fi
    [ "$check" = pass ]
}

echo "$N runs of ${DUR}s (~$(( N * (DUR + 6) / 60 )) min): probes $PROBE_RATE pps;" \
     "background $BG_FLOWS flows, rate U($BG_RATE_MIN, $BG_RATE_MAX) pps per ON," \
     "ON lognormal(median $ON_MEDIAN s, sigma $ON_SIGMA) in [$ON_MIN, $ON_MAX] s," \
     "OFF Exp($OFF_MEAN s); s1 port 3 at $SHAPE_RATE pps depth $DEPTH"
passed=0; failed=0; skipped=0
for i in $(seq 1 "$N"); do
    seed=$((FIRST_SEED + i - 1))
    name=$(printf '%s%03d' "$PREFIX" "$seed")
    if [ -e "$OUT/$name.csv" ] && [ -z "${OVERWRITE:-}" ]; then
        echo "$name: exists, skipped (OVERWRITE=1 to redo)"
        skipped=$((skipped + 1))
        continue
    fi
    if run_one "$name" "$seed"; then
        passed=$((passed + 1))
        echo "$name: seed $seed, check_csv pass"
    else
        failed=$((failed + 1))
        echo "$name: seed $seed, FAILED (see $OUT/$name.check / .collector.log)" >&2
    fi
    sleep 2      # let the queue drain before the next run
done
echo "done: $passed passed, $failed failed, $skipped skipped"
echo "next: .venv/bin/python analysis/split.py '$OUT/$PREFIX*.csv'"
