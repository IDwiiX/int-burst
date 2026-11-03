#!/bin/bash
# Rate-limit s1's egress port toward s2 so a queue builds inside BMv2.
# BMv2 drains each egress queue at <rate> packets/s and tail-drops beyond
# <depth> packets. deq_qdepth in the INT hop is measured against this queue.
#
# usage: control/shape_queue.sh <rate_pps> <depth_pkts>
#        control/shape_queue.sh reset      (rate 0 = unlimited, depth 64 = BMv2 default)
# No sudo needed: s1's Thrift server listens on 127.0.0.1:9090 in the root netns.
set -euo pipefail
REPO=$(cd "$(dirname "$0")/.." && pwd)
PORT=${PORT:-3}
THRIFT=${THRIFT:-9090}

case "${1:-}" in
reset)
    rate=0; depth=64 ;;
*[!0-9]*|"")
    echo "usage: $0 <rate_pps> <depth_pkts> | reset" >&2; exit 2 ;;
*)
    rate=$1; depth=${2:?depth_pkts missing} ;;
esac

# Under set -e a failed $(...) would exit here silently, so test it.
if ! out=$(printf 'set_queue_rate %s %s\nset_queue_depth %s %s\n' "$rate" "$PORT" "$depth" "$PORT" |
           "$REPO/scripts/sswitch_cli.sh" --thrift-port "$THRIFT" 2>&1) ||
   grep -qiE 'error|invalid|could not' <<<"$out"; then
    echo "$0: simple_switch_CLI failed:" >&2
    echo "$out" >&2; exit 1
fi
echo "s1 (thrift $THRIFT) port $PORT: rate=${rate} pps depth=${depth} pkts"
