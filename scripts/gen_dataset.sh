#!/bin/bash
# Generate N seeded runs end to end: collector (h2) + sink (h22) + on/off UDP
# background (h11) + INT probes (h1). Mininet must be up (make run).
#   sudo [MODE=fifo|prio] scripts/gen_dataset.sh N [FIRST_SEED]
#   sudo DUR=30 PREFIX=try scripts/gen_dataset.sh 1        # quick trial
# MODE (default fifo) picks the probe transport (control/shape_queue.sh):
#   fifo  probes share s1's queue with the data, port at SHAPE_RATE
#   prio  probes take a strict-priority queue, data paced at SHAPE_RATE - PROBE_RATE
# Before every run the switch's probe_prio register is read back over Thrift
# and written to .run; if it does not match MODE the script aborts (exit 3).
# Run i uses seed FIRST_SEED+i-1 (default 1) for its burst schedule and is
# written as data/<PREFIX><seed, 3 digits>.* (default data/ds001.*):
#   .csv .meta     collector (.collector.log has its stderr: attach mode, counters)
#   .sent          probe sender      .sched .bsent   background sender
#   .recv .rxb     background sink   .check          check_csv.py output
#   .clock         CLOCK_REALTIME - CLOCK_MONOTONIC once per second during the run
#                  (scripts/clock_gate.py; BMv2 stamps with the first, the rest with
#                  the second: Amendment 3 of data/m5-prereg.md)
#   .run           key=value record: seed, mode, queue commands, rates, CPUs, s1's
#                  packet counters and queue drops, git commit, kernel, BMv2, p4c and
#                  bpftool versions, clock_samples, clock_changes (> 1 ms) and
#                  clock_max_change_ms from .clock, check_csv=pass|fail
# In prio a run also fails if s1 dropped any probe at its queue (probe_in - probe_out).
# Complete runs are skipped unless OVERWRITE=1. A run is complete once its .run
# record has its check_csv line, which is written last: a run cut short (Ctrl-C,
# a crash) or aborted on a mode mismatch is recorded again. A failed run is
# recorded and the next one starts; analysis/split.py excludes runs without
# check_csv=pass.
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
MODE=${MODE:-fifo}
case "$MODE" in
fifo) want_prio=0 ;;
prio) want_prio=1 ;;
*) echo "gen_dataset.sh: MODE must be fifo or prio, not '$MODE'" >&2; exit 2 ;;
esac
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
CLOCK=${CLOCK:-scripts/clock_gate.py}   # per-run clock log, stdlib only
VPY=${VPY:-.venv/bin/python}      # check_csv.py: pandas

[ -x build/collector ] || { echo "gen_dataset.sh: build/collector missing, run make" >&2; exit 2; }
[ -x "$VPY" ] || { echo "gen_dataset.sh: $VPY missing, run make venv" >&2; exit 2; }
mkdir -p "$OUT"

# Every queue command goes into each .run as sent.
shape_out=$(MODE="$MODE" PROBE_RATE="$PROBE_RATE" control/shape_queue.sh "$SHAPE_RATE" "$DEPTH")
echo "$shape_out"
queue_cmds=$(sed -n 's/^cmd: //p' <<<"$shape_out" | paste -sd'|' | sed 's/|/; /g')
git_commit=$(git -c safe.directory="$REPO" rev-parse --short HEAD 2>/dev/null || echo unknown)
git_dirty=$(git -c safe.directory="$REPO" diff --quiet HEAD 2>/dev/null && echo 0 || echo 1)
# Installed versions of the kernel and the tools the testbed is built and run
# with (Amendment 2, section 5 of data/m5-prereg.md); "unknown" if one is not found.
# bpftool: the one the Makefile takes.
tool_versions() {
    local v bt
    v=$(uname -r 2>/dev/null) || true
    echo "kernel=${v:-unknown}"
    v=$(simple_switch_grpc --version 2>/dev/null | head -1) || true
    echo "bmv2=${v:-unknown}"
    v=$(p4c-bm2-ss --version 2>&1 | sed -n 's/^Version //p' | head -1) || true    # prints to stderr
    echo "p4c=${v:-unknown}"
    bt=$(compgen -G "${BPFTOOL_GLOB:-/usr/lib/linux-tools/*/bpftool}" | sort | tail -1) || true
    v=""
    [ -z "$bt" ] || v=$("$bt" version 2>/dev/null | head -1 | sed 's/^bpftool //') || true
    echo "bpftool=${v:-unknown}${v:+ ($bt)}"
}
versions=$(tool_versions)
sw_cpus() {   # affinity of the BMv2 with this device id, as taskset reports it
    local pid
    pid=$(pgrep -f "^simple_switch_grpc.*--device-id $1 " | head -1) || true
    if [ -n "$pid" ]; then taskset -cp "$pid" | awk '{print $NF}'; else echo none; fi
}

# s1's counters at the bottleneck port into the named associative array.
read_counters() {
    local -n into=$1
    local k v out
    out=$(control/s1_state.sh counters) || return 1
    while IFS='=' read -r k v; do into[$k]=$v; done <<<"$out"
}
delta() { echo $(( ($2 - $1) & 0xFFFFFFFF )); }     # u32 counters wrap

# A run's record is complete: .run ends with its check_csv line and the run was
# not aborted. An interrupted run leaves a .csv but no such .run.
run_complete() {
    [ -f "$1.run" ] && grep -q '^check_csv=' "$1.run" && ! grep -q '^aborted=' "$1.run"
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
    local name=$1 seed=$2 base=$OUT/$1 fail="" kpid cpid spid bpid prio_read clock_fields
    local -A c0=() c1=()
    rm -f "$base".{csv,meta,collector.log,sent,sched,bsent,recv,rxb,check,clock,run}

    # The transport actually set in the switch, read back, not assumed.
    prio_read=$(control/s1_state.sh mode) || prio_read=unreadable
    if [ "$prio_read" != "$want_prio" ]; then
        printf 'run=%s\nseed=%s\nmode=%s\nprobe_prio_readback=%s\nqueue_cmds=%s\ncheck_csv=fail\naborted=mode_mismatch\n' \
            "$name" "$seed" "$MODE" "$prio_read" "$queue_cmds" >"$base.run"
        [ -z "${SUDO_USER:-}" ] || chown "$SUDO_USER": "$base.run" 2>/dev/null || true
        echo "gen_dataset.sh: s1 probe_prio reads back as $prio_read but MODE=$MODE needs $want_prio; aborting" >&2
        exit 3
    fi
    if ! read_counters c0; then
        echo "$name: could not read s1's counters" >&2
        return 1
    fi

    # realtime - monotonic once per second, from before the collector starts
    # until after it stops (Amendment 3).
    taskset -c "$COLLECTOR_CPUS" $PY "$CLOCK" log "$base.clock" &
    kpid=$!
    $INNS h2 taskset -c "$COLLECTOR_CPUS" build/collector -i eth0 -o "$base.csv" \
        2>"$base.collector.log" &
    cpid=$!
    $INNS h22 taskset -c "$SINK_CPUS" $PY traffic/udp_sink.py --log "$base.recv" >/dev/null &
    spid=$!
    PIDS=("$kpid" "$cpid" "$spid")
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
    kill -TERM "$kpid" 2>/dev/null || true
    wait "$kpid" 2>/dev/null || true
    PIDS=()
    clock_fields=$($PY "$CLOCK" summary "$base.clock") ||
        clock_fields=$'clock_samples=unknown\nclock_changes=unknown\nclock_max_change_ms=unknown'

    # Packets into and out of s1's queues during this run. The queues are empty
    # before and after, so in - out is what a full queue dropped.
    local probe_in=unknown probe_out=unknown data_in=unknown data_out=unknown
    local probe_drops=unknown data_drops=unknown drops_check=na
    if read_counters c1; then
        probe_in=$(delta "${c0[probe_in]}" "${c1[probe_in]}")
        probe_out=$(delta "${c0[probe_out]}" "${c1[probe_out]}")
        data_in=$(delta "${c0[data_in]}" "${c1[data_in]}")
        data_out=$(delta "${c0[data_out]}" "${c1[data_out]}")
        probe_drops=$(delta "$probe_out" "$probe_in")
        data_drops=$(delta "$data_out" "$data_in")
    else
        echo "$name: could not read s1's counters after the run" >&2
        fail=1
    fi
    # prio: the probe queue must never drop. (fifo drops probes when the shared queue is full.)
    if [ "$MODE" = prio ]; then
        if [ "$probe_drops" = 0 ]; then
            drops_check=pass
        else
            drops_check=fail
            echo "$name: s1 dropped $probe_drops probes at its queue in prio mode" >&2
            fail=1
        fi
    fi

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
mode=$MODE
probe_prio_readback=$prio_read
queue_cmds=$queue_cmds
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
$versions
t_end_real=$(date -Is)
probe_loss=${probe_loss:-unknown}
probe_loss_not_full=${probe_loss_nf:-unknown}
bg_loss=$bg_loss
s1_probe_in=$probe_in
s1_probe_out=$probe_out
s1_probe_queue_drops=$probe_drops
s1_data_in=$data_in
s1_data_out=$data_out
s1_data_queue_drops=$data_drops
probe_queue_drops_check=$drops_check
$clock_fields
check_csv=$check
EOF
    if [ -n "${SUDO_USER:-}" ]; then
        chown "$SUDO_USER": "$base".* 2>/dev/null || true
    fi
    [ "$check" = pass ]
}

echo "$N runs of ${DUR}s (~$(( N * (DUR + 8) / 60 )) min), mode $MODE: probes $PROBE_RATE pps;" \
     "background $BG_FLOWS flows, rate U($BG_RATE_MIN, $BG_RATE_MAX) pps per ON," \
     "ON lognormal(median $ON_MEDIAN s, sigma $ON_SIGMA) in [$ON_MIN, $ON_MAX] s," \
     "OFF Exp($OFF_MEAN s); s1 port 3 at $SHAPE_RATE pps depth $DEPTH"
passed=0; failed=0; skipped=0
for i in $(seq 1 "$N"); do
    seed=$((FIRST_SEED + i - 1))
    name=$(printf '%s%03d' "$PREFIX" "$seed")
    if run_complete "$OUT/$name" && [ -z "${OVERWRITE:-}" ]; then
        echo "$name: exists, skipped (OVERWRITE=1 to redo)"
        skipped=$((skipped + 1))
        continue
    fi
    if [ -e "$OUT/$name.csv" ] && ! run_complete "$OUT/$name"; then
        echo "$name: found an incomplete recording (no finished .run), recording it again"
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
