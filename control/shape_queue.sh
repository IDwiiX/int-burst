#!/bin/bash
# Set s1's egress port toward s2 for one of the two Milestone 4 transports, so
# a queue builds inside BMv2. s1 must run with --priority-queues 2
# ("priority_queues": 2 in topo/topology.json). BMv2 paces each priority queue
# on its own and has no port-level limit, so the port total is set per queue:
#
#   MODE=fifo  queue 0: <rate>, <depth>   probes and data share it
#              queue 1: <rate>, <depth>   unused
#              probe_prio = 0             port total <rate>
#   MODE=prio  queue 0: <rate> - PROBE_RATE, <depth>   data only
#              queue 1: unlimited, <depth>             probes, served first
#              probe_prio = 1             port total (<rate> - PROBE_RATE) + probes
#
# With the data queue at <rate> - PROBE_RATE the backlog in packets follows the
# same path in both modes (SPEC.md, "Invariant"). deq_qdepth in a hop is the
# depth of the packet's own queue.
#
# usage: [MODE=fifo|prio] [PROBE_RATE=pps] control/shape_queue.sh <rate_pps> <depth_pkts>
#        control/shape_queue.sh reset   (unlimited, depth 64 = BMv2 default, probe_prio 0)
# Prints "cmd: ..." for every command sent and "probe_prio=<value read back>";
# fails if the register does not read back as written.
# No sudo needed: s1's Thrift server listens on 127.0.0.1:9090 in the root netns.
set -euo pipefail
REPO=$(cd "$(dirname "$0")/.." && pwd)
PORT=${PORT:-3}
THRIFT=${THRIFT:-9090}
MODE=${MODE:-fifo}
usage() { echo "usage: [MODE=fifo|prio] [PROBE_RATE=pps] $0 <rate_pps> <depth_pkts> | reset" >&2; exit 2; }

case "${1:-}" in
reset)
    MODE=reset; r0=0; r1=0; depth=64; prio=0 ;;
*[!0-9]*|"")
    usage ;;
*)
    rate=$1; depth=${2:?depth_pkts missing}
    case "$MODE" in
    fifo)
        r0=$rate; r1=$rate; prio=0 ;;
    prio)
        probe=${PROBE_RATE:?MODE=prio needs PROBE_RATE (the data queue gets rate - PROBE_RATE)}
        case "$probe" in *[!0-9]*) echo "$0: PROBE_RATE must be a whole number of pkt/s" >&2; exit 2 ;; esac
        r0=$((rate - probe)); r1=0; prio=1
        [ "$r0" -gt 0 ] || { echo "$0: rate $rate leaves nothing for data after $probe pkt/s of probes" >&2; exit 2; }
        ;;
    *)
        echo "$0: MODE must be fifo or prio, not '$MODE'" >&2; exit 2 ;;
    esac ;;
esac

# A switch started with one queue answers the per-queue commands with a Thrift
# exception, after applying some of them. Look at its command line first.
sw=$(pgrep -af -- "--thrift-port $THRIFT( |\$)" | grep -E '^[0-9]+ +([^ ]*/)?simple_switch(_grpc)? ' | head -1) || true
if [ -n "$sw" ] && ! grep -qE -- '--priority-queues +([2-9]|[1-9][0-9])' <<<"$sw"; then
    echo "$0: the switch on Thrift port $THRIFT is running without --priority-queues 2:" >&2
    echo "  $sw" >&2
    echo "$0: it was started before topo/topology.json asked for two queues. Restart Mininet" >&2
    echo "  (in its terminal: exit, then 'make stop' and 'make run') and run this again." >&2
    exit 1
fi

cmds=(
    "set_queue_depth $depth $PORT 0"
    "set_queue_depth $depth $PORT 1"
    "set_queue_rate $r0 $PORT 0"
    "set_queue_rate $r1 $PORT 1"
    "register_write MyIngress.probe_prio 0 $prio"
)
# Under set -e a failed $(...) would exit here silently, so test it.
if ! out=$( { printf '%s\n' "${cmds[@]}"; echo "register_read MyIngress.probe_prio 0"; } |
           "$REPO/scripts/sswitch_cli.sh" --thrift-port "$THRIFT" 2>&1) ||
   grep -qiE 'error|invalid|could not|traceback' <<<"$out"; then
    echo "$0: simple_switch_CLI failed:" >&2
    echo "$out" >&2
    echo "$0: was s1 started with --priority-queues 2 and the current P4 program? (make stop; make run)" >&2
    exit 1
fi
printf 'cmd: %s\n' "${cmds[@]}"
back=$(sed -n 's/.*probe_prio\[0\]= *\([0-9][0-9]*\).*/\1/p' <<<"$out" | tail -1)
echo "probe_prio=${back:-unreadable}"
if [ "${back:-}" != "$prio" ]; then
    echo "$0: probe_prio reads back as '${back:-nothing}', expected $prio" >&2
    exit 1
fi
echo "s1 (thrift $THRIFT) port $PORT, $MODE: queue 0 rate=${r0} pps, queue 1 rate=${r1} pps (0 = unlimited), depth=${depth} pkts each, probe_prio=$prio"
