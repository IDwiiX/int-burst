#!/bin/bash
# Run a command inside a Mininet host's network namespace, from any terminal.
# usage: sudo scripts/inns.sh <host> <cmd> [args...]
# Mininet hosts are "bash ... mininet:<name>" processes; mnexec -a joins
# their netns. Inside the host the interface is eth0 (renamed by P4Host).
set -euo pipefail
host=${1:?host}; shift
pids=$(pgrep -f "mininet:${host}\$" || true)
if [ "$(wc -w <<<"$pids")" -ne 1 ]; then
    echo "need exactly one Mininet process for $host, found: ${pids:-none}" >&2
    exit 1
fi
exec mnexec -a "$pids" "$@"
