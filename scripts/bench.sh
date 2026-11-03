#!/bin/bash
# UDP forwarding benchmark: constant-rate staircase per path, to find BMv2's
# packet-rate ceiling on this host. Mininet must be up (make run) in another
# terminal. Shaping is reset first, so no queue limits the rate.
#   sudo scripts/bench.sh
#   sudo PATHS="s1" RATES="2600 2700 2800" scripts/bench.sh     # fine pass
# Then: .venv/bin/python analysis/bench.py data/bench
#
# Paths (sender -> sink): self = h11 -> h11 loopback (no switch, sender check),
# s1 = h11 -> h1, s2 = h22 -> h2 (port 9000, not the INT port), s1s2 = h11 -> h22.
# Each step sends --len 1000 B at one rate for DUR seconds; sender on CPU 7,
# sink on CPUs 0,1 (BMv2 has 2-5). A path stops early once every rep at a rate
# lost more than 10%. Output: $OUT/<path>-<rate>-<rep>.{bsent,recv,rxb}.
set -Eeuo pipefail
# set -e alone exits without a word; say which command failed.
trap 'rc=$?; echo "bench.sh: line $LINENO: \"$BASH_COMMAND\" failed (exit $rc), stopping" >&2' ERR
REPO=$(cd "$(dirname "$0")/.." && pwd)
cd "$REPO"

PATHS=${PATHS:-"self s1 s2 s1s2"}
RATES=${RATES:-"500 1000 1500 2000 2500 3000 3500 4000 4500 5000 5500 6000"}
REPS=${REPS:-3}
DUR=${DUR:-10}
OUT=${OUT:-data/bench}
LEN=${LEN:-1000}
SENDER_CPUS=${SENDER_CPUS:-7}
SINK_CPUS=${SINK_CPUS:-0,1}
INNS=${INNS:-scripts/inns.sh}     # override only for an offline dry run
PY=${PY:-python3}
SHAPE=${SHAPE:-1}                 # 0 = do not touch s1's shaping (dry run)

mkdir -p "$OUT"
if [ "$SHAPE" = 1 ]; then
    control/shape_queue.sh reset
fi

nsteps=$(( $(wc -w <<<"$PATHS") * $(wc -w <<<"$RATES") * REPS ))
echo "at most $nsteps steps of ${DUR}s (+~4s each): ~$(( nsteps * (DUR + 4) / 60 )) min"

for path in $PATHS; do
    case $path in
    self) src=h11; dst=h11; ip=127.0.0.1 ;;
    s1)   src=h11; dst=h1;  ip=10.0.1.1 ;;
    s2)   src=h22; dst=h2;  ip=10.0.2.2 ;;
    s1s2) src=h11; dst=h22; ip=10.0.2.22 ;;
    *) echo "unknown path $path" >&2; exit 2 ;;
    esac
    for rate in $RATES; do
        bad=0
        for rep in $(seq 1 "$REPS"); do
            name=$OUT/$path-$rate-$rep
            $INNS $dst taskset -c "$SINK_CPUS" $PY traffic/udp_sink.py --port 9000 \
                --idle 2 --duration $((DUR + 15)) --log "$name.recv" >/dev/null &
            sink=$!
            sleep 0.5
            $INNS $src taskset -c "$SENDER_CPUS" $PY traffic/udp_burst.py --dst $ip --port 9000 \
                --rate "$rate" --len "$LEN" --off 0 --duration "$DUR" \
                --summary "$name.bsent" >/dev/null
            wait $sink
            sent=$(sed -n 's/^sent=//p' "$name.bsent")
            uniq=$(sed -n 's/^unique=//p' "$name.recv")
            drops=$(sed -n 's/^sock_drops=//p' "$name.recv")
            loss=$(awk -v s="$sent" -v u="$uniq" -v d="$drops" \
                'BEGIN { d = (d ~ /^[0-9]+$/) ? d : 0; printf "%.3f", s ? 100 * (s - u - d) / s : 100 }')
            echo "$path rate=$rate rep=$rep sent=$sent unique=$uniq sock_drops=$drops loss=${loss}%"
            if awk -v l="$loss" 'BEGIN { exit !(l > 10) }'; then
                bad=$((bad + 1))
            fi
            sleep 1
        done
        if [ "$bad" -eq "$REPS" ]; then
            echo "$path: every rep at $rate pps lost >10%, skipping higher rates"
            break
        fi
    done
done

if [ -n "${SUDO_USER:-}" ]; then
    chown -R "$SUDO_USER": "$OUT"
fi
echo "done; next: .venv/bin/python analysis/bench.py $OUT"
