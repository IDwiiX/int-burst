#!/bin/bash
# Pack the paper's recordings into one archive for a data repository (Zenodo).
# Nothing is uploaded: that is done by hand.
#   scripts/package_data.sh        # build/dataset/int-burst-recordings.tar.xz and .sha256
# In it: every data/{ds*,m4-*,m5-*,m5b-*} run (E1, E2, E3) with its raw
# per-probe CSV, which git ignores, and its side files; SHA256SUMS; README.md.
# DATA, OUT, EXPECT (number of runs) and JOBS (xz threads) can be overridden.
set -euo pipefail
cd "$(dirname "$0")/.."
DATA=${DATA:-data} OUT=${OUT:-build/dataset} EXPECT=${EXPECT:-184} JOBS=${JOBS:-4}
NAME=int-burst-recordings

runs=$(find "$DATA" -maxdepth 1 -name '*.csv' -printf '%f\n' | sed 's/\.csv$//' |
    grep -E '^(ds[0-9]{3}|m4-(fifo|prio)-[0-9]{3}|m5-(fifo|prio)-[0-9]{3}|m5b-(cal2-)?(fifo|prio)-[0-9]{3})$' | sort || true)
n=$(grep -c . <<< "$runs" || true)
if [ "$n" -ne "$EXPECT" ]; then
    echo "package_data.sh: found $n recordings in $DATA, expected $EXPECT; nothing written" >&2
    exit 1
fi

tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
top=$tmp/$NAME
mkdir -p "$top/data" "$OUT"
while read -r r; do
    for f in "$DATA/$r".*; do ln -s "$(realpath "$f")" "$top/data/"; done
done <<< "$runs"

cat > "$top/README.md" <<EOF
# int-burst: recorded runs

The $n runs behind "Where and When: The Freshness of In-Band Telemetry for
Warning of Queue Build-ups". Code, frozen models, result files and the paper's
scripts are in the code repository; unpack this archive over it, so that the
files land in its \`data/\` folder. Recorded at repository commits named in each
\`.run\` file; packed at $(git rev-parse --short HEAD 2>/dev/null || echo unknown).

| Prefix | Runs of |
|---|---|
| \`ds\` | E1 (Milestone 3's dataset) |
| \`m4-fifo-\`, \`m4-prio-\` | E2, seeds 101-130 |
| \`m5-fifo-\`, \`m5-prio-\` | E3, Campaign A, seeds 201-220 |
| \`m5b-fifo-\`, \`m5b-prio-\` | E3, Campaign B, seeds 231-250; seed 200 is a failed calibration |
| \`m5b-cal2-\` | the repeated calibration, seed 200 |

Per run: \`.csv\` one row per probe and hop; \`.sent\` probe sender; \`.sched\`,
\`.bsent\` background sender; \`.recv\`, \`.rxb\` background sink; \`.meta\`,
\`.collector.log\` collector; \`.clock\` clock log; \`.check\` format check; \`.run\`
settings, versions and counters. The header of \`scripts/gen_dataset.sh\` describes
them. The column \`arr_since\` is recorded in \`m5b-\` runs only; in \`m5-\` runs it
is 0 throughout and means "not recorded".

Not every run is used: \`data/split.json\` and \`data/m4-split.json\` list the
excluded ones. Times are in the virtual machine's clock. Check the files with
\`sha256sum -c SHA256SUMS\`.
EOF

(cd "$top" && find -L data README.md -type f | sort | xargs -d '\n' -P "$JOBS" -n 50 sha256sum | sort -k2 > SHA256SUMS)
tar -C "$tmp" -h --sort=name --owner=0 --group=0 --numeric-owner -cf - "$NAME" | xz -T"$JOBS" -3 > "$OUT/$NAME.tar.xz"
(cd "$OUT" && sha256sum "$NAME.tar.xz" > "$NAME.tar.xz.sha256")
echo "$OUT/$NAME.tar.xz: $n runs, $(wc -l < "$top/SHA256SUMS") files, $(du -h "$OUT/$NAME.tar.xz" | cut -f1)"
