#!/bin/bash
# Read s1's Milestone 4 state over Thrift (no sudo, see shape_queue.sh).
#   control/s1_state.sh mode       -> the probe_prio register: 0 = fifo, 1 = prio
#   control/s1_state.sh counters   -> probe_in= probe_out= data_in= data_out=  for the
#                                     bottleneck port, one per line (u32, they wrap)
# Per port, probe_in - probe_out and data_in - data_out are the packets a full
# queue dropped, once the queues are empty.
set -euo pipefail
REPO=$(cd "$(dirname "$0")/.." && pwd)
PORT=${PORT:-3}
THRIFT=${THRIFT:-9090}

cli() {
    local out
    if ! out=$("$REPO/scripts/sswitch_cli.sh" --thrift-port "$THRIFT" 2>&1) ||
       grep -qiE 'error|invalid|could not|traceback' <<<"$out"; then
        echo "$0: simple_switch_CLI failed:" >&2
        echo "$out" >&2
        return 1
    fi
    echo "$out"
}
value() {   # value <register> <index>: the number after "<register>[<index>]= "
    sed -n "s/.*$1\[$2\]= *\([0-9][0-9]*\).*/\1/p" | tail -1
}

case "${1:-}" in
mode)
    out=$(echo "register_read MyIngress.probe_prio 0" | cli)
    v=$(value probe_prio 0 <<<"$out")
    [ -n "$v" ] || { echo "$0: could not read probe_prio" >&2; exit 1; }
    echo "$v" ;;
counters)
    out=$(printf 'register_read %s '"$PORT"'\n' MyIngress.probe_in MyEgress.probe_out \
              MyIngress.arr_cnt MyEgress.data_out | cli)
    for pair in probe_in:probe_in probe_out:probe_out data_in:arr_cnt data_out:data_out; do
        v=$(value "${pair#*:}" "$PORT" <<<"$out")
        [ -n "$v" ] || { echo "$0: could not read ${pair#*:}" >&2; exit 1; }
        echo "${pair%%:*}=$v"
    done ;;
*)
    echo "usage: $0 mode | counters" >&2; exit 2 ;;
esac
