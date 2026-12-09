# Presentation commands

Run everything from `~/int-burst`. The test plan in `docs/runbook.md` is older than Milestone 2 and
still uses `traffic/burst.py` and iperf3, so use this sheet instead.

**Checked on 2026-11-06**

- Sections 1 and 2 were run. Results match the committed files byte for byte, except the
  one difference noted in section 2.
- Sections 3 to 7 need sudo and Mininet and were **not** run. They come from the scripts,
  the logs and the README, so try them once before the presentation.

## Which command for which question

| The professor asks about | Section | Takes |
|---|---|---|
| Do the tests pass? | 1 | under 1 min |
| Milestone 2 baseline table (EWMA+slope vs. threshold) | 2 | seconds |
| Telemetry lag (only 16% usable) | 2 | seconds |
| Train/test split, why ds035 is excluded | 2 | seconds |
| Forwarding ceilings 2500 / 3000 / 2000 pkt/s | 2 (from data), 6 (live) | seconds / ~1 min / ~33 min |
| Fluid model predictions | 2 | seconds |
| Milestone 1 baselines, run b | 2 (from data), 5.6 (live) | seconds / ~2 min |
| "Run a new experiment now" | 4 | ~40 s |
| Do probes carry both hops? Does XDP drop them? | 5.1, 5.2 | ~1 min each |
| Is other traffic affected? | 5.3 | ~2 min |
| Is the background sender precise? | 5.4 | ~1 min |
| Is each switch pinned to its own core? | 5.5 | seconds |

## Do not run these

They replace your original results. **The per-probe CSVs (`data/*.csv`) are not in git, so
a lost `data/ds*.csv` cannot be recovered.**

| Do not run | Why | Run this instead |
|---|---|---|
| `OVERWRITE=1 scripts/gen_dataset.sh` with the default prefix | deletes `data/ds*` | `PREFIX=demo` (section 4) |
| `scripts/bench.sh` without `OUT=` | overwrites `data/bench/` | `OUT=data/bench-demo` (section 6) |
| `analysis/split.py` without `--out` | rewrites `data/split.json` | `--out $R/split.json` |
| `analysis/analyze.py`, `run_quality.py`, `telemetry_lag.py`, `bench.py` without a separate output path | rewrite tracked results | the section 2 commands |

**Test runs:** the report gives baseline scores for the training runs only, because the 12
test runs are kept for the final evaluation. `ds001` is a test run, so demonstrate
single-run analysis on `ds002`, a training run.

## 1. Tests (no network, no sudo)

```bash
for t in tests/test_{analyze,bench,check_csv,fluid,run_quality,split,telemetry_lag,traffic}.py; do
  .venv/bin/python "$t" && echo "PASS $t" || echo "FAIL $t"
done
~/p4dev-python-venv/bin/python tests/test_pinning.py && echo "PASS tests/test_pinning.py"
~/p4dev-python-venv/bin/python tests/p4_offline.py     # P4 path through BMv2 pcap mode; last line: PASS
```

Rebuild if needed (nothing happens if the build is up to date):

```bash
make
```

## 2. Reproduce the report's numbers from the recorded data (no network, no sudo)

These write to `/tmp/replay`, so your results stay as they are. `cmp` prints nothing when
the files are identical.

```bash
R=/tmp/replay; mkdir -p "$R"
```

**Milestone 2 baselines (report table `tab:sweep`).** Expect 27 runs and 965 bursts. At
h=10, EWMA+slope gets precision 0.639, recall 0.978, F1 0.773, lead 12.82 ms; the threshold
gets precision 0.098, recall 0.995, F1 0.178.

```bash
.venv/bin/python analysis/analyze.py --Q 20 --k 5 --split data/split.json --part train --h-sweep --out $R/m2-train
cmp $R/m2-train.hsweep.json data/m2-train.hsweep.json
```

The figure is `data/m2-train.hsweep.png`.

**Telemetry lag (Discussion).** Expect qtime at depth 20 of 14.1 samples, 944 predicted
bursts, index lead 6.0, alarm qtime 9.0, lead after lag -2.4, positive for 16%.

```bash
.venv/bin/python analysis/telemetry_lag.py --out $R/lag.json
cmp $R/lag.json data/m2-lag-train.json
```

**Dataset split.** Expect 27 train, 12 test, 1 excluded (`ds035`). The split uses seed 0
and a 30% test fraction.

```bash
.venv/bin/python analysis/split.py 'data/ds*.csv' --out $R/split.json
cmp $R/split.json data/split.json
```

**Acceptance check on one run.** `ds002` passes. `ds035` shows the failed checks (9.758%
loss at a non-full queue, 11.418% in total) and exits with code 1.

```bash
.venv/bin/python analysis/check_csv.py data/ds002 --depth 64
.venv/bin/python analysis/check_csv.py data/ds035 --depth 64
```

**One training run in detail.** Expect 32 bursts. EWMA+slope gets F1 0.865 at h=10.

```bash
.venv/bin/python analysis/analyze.py data/ds002.csv --Q 20 --k 5 --h 10 --sched data/ds002.sched --out $R/ds002
```

The plot is `$R/ds002.qdepth.png`.

**Per-run quality (appendix table).** Expect 22 on-time runs (x1.09 of predicted bursts,
correlation 0.90) and 17 late runs (x1.22, correlation 0.45).

```bash
.venv/bin/python analysis/run_quality.py --csv $R/runs.csv --tex $R/run_quality.tex
cmp $R/run_quality.tex report/run_quality.tex
```

**Forwarding ceilings from the recorded benchmark.** Expect s1 2500, s2 3000, s1+s2
2000 pkt/s, and 6000 for the sender alone. Copy the data first, because `bench.py` writes
into the directory it reads.

```bash
cp -r data/bench $R/bench
.venv/bin/python analysis/bench.py $R/bench
cmp $R/bench/summary.json data/bench/summary.json
```

`logs/bench-analysis.txt` shows higher ceilings (3000 / 3500 / 2500). That is the older
loss-only rule. The report also limits delay to 3x its value at 500 pkt/s, which gives the
lower numbers.

**Fluid model.** The 40 x 90 s prediction gives 1224 bursts in total, and the 30 s trial
gives 10.

```bash
.venv/bin/python analysis/fluid.py --seeds 1-40 --duration 90 --out $R/f40.csv
cmp $R/f40.csv data/fluid/m2-dataset-40x90s.csv
.venv/bin/python analysis/fluid.py --seeds 1-20 --duration 60 --out $R/f20.csv
cmp $R/f20.csv data/fluid/m2-60s.csv
.venv/bin/python analysis/fluid.py --seeds 1 --duration 30 --out $R/f1.csv
cmp $R/f1.csv data/fluid/m2-trial-seed1-30s.csv
```

**Milestone 1, run b.** Expect 27 bursts. The threshold gets precision 0.087, recall 0.963,
F1 0.160, lead 9.15 ms; EWMA+slope gets precision 0.350, recall 0.778, F1 0.483, lead
5.18 ms.

```bash
.venv/bin/python analysis/check_csv.py data/b
.venv/bin/python analysis/analyze.py data/b.csv --Q 20 --k 5 --h 10 --sched data/b.sched --out $R/b
diff $R/b.results.json data/b.results.json
```

`diff` shows five extra lines (`stall_ms`, `stalls`, `stall_samples_frac`,
`max_arrival_gap_ms`, `bursts_stall_before`). The code added these stall fields after this
file was committed. The baseline scores are identical.

**Trial run try001.** Expect 10 bursts and an EWMA+slope F1 of 0.790.

```bash
.venv/bin/python analysis/analyze.py data/try001.csv --Q 20 --k 5 --h 10 --sched data/try001.sched --out $R/try001
cmp $R/try001.results.json data/try001.results.json
```

**Report PDF.**

```bash
(cd report && latexmk -pdf -interaction=nonstopmode -outdir=$R/tex report.tex)
```

**Test-run sweep: only if the professor explicitly asks.** It prints the held-out scores, so
seeing them means they are no longer untouched for Milestone 3. To show the result is
reproducible without displaying any scores:

```bash
.venv/bin/python analysis/analyze.py --Q 20 --k 5 --split data/split.json --part test --h-sweep --out $R/m2-test > /dev/null
cmp $R/m2-test.hsweep.json data/m2-test.hsweep.json && echo identical
```

## 3. Start the network

Open a terminal for each role and run `cd ~/int-burst` in each. **T1** stays in the Mininet
CLI.

```bash
source ~/p4dev-python-venv/bin/activate
make run
```

```
mininet> pingall
mininet> h1 ping -c 3 h2
```

From another terminal, check that the switches run without per-packet logging. The command
line should have no `--log-console`, `--pcap` or `--nanolog`:

```bash
ps -o args= -C simple_switch_grpc
```

## 4. New end-to-end experiment

One command applies the shaping and starts the collector, sink, background sender and
probes. It then runs the acceptance check. The arguments are the number of runs and the
first seed.

```bash
sudo DUR=30 PREFIX=demo scripts/gen_dataset.sh 1 1
cat data/demo001.check
cat data/demo001.collector.log
.venv/bin/python analysis/analyze.py data/demo001.csv --Q 20 --k 5 --h 10 --sched data/demo001.sched
.venv/bin/python analysis/analyze.py data/demo001.csv --Q 20 --k 5 --h-sweep --out data/demo001
```

Outputs are `data/demo001.qdepth.png` and `data/demo001.hsweep.png`. For another run, change
the last number (`... 1 2` writes `demo002`, seed 2). If a name already exists, the script
skips that run.

**Compare with `try001`, the same seed and duration:** every `check_csv` line passes, 2 rows
per probe, native XDP, `rb_fail=0`, about 1.09% probe loss, 10 bursts.

**Expect close numbers, not identical ones.** The seed fixes the planned traffic schedule,
but the testbed runs in real time and BMv2 timing varies. Analysis of recorded data is
deterministic (section 2); a new live run is not. A failed `check_csv` can also happen: 1 of
the 40 dataset runs (`ds035`) failed, and the report attributes it to the VM slowing down.

The commands behind the recorded data are below. **Do not run them during the presentation:**
the dataset takes about 64 minutes, and the existing runs would simply be skipped.

```bash
sudo DUR=30 PREFIX=try scripts/gen_dataset.sh 1     # try001
sudo DUR=90 scripts/gen_dataset.sh 40 1             # ds001-ds040
```

## 5. Individual live tests

Mininet must be running. Commands marked T3/T4/T5 go in separate terminals. Start them in
the order shown. Press Ctrl-C in the collector terminal when the sender finishes.

### 5.1 INT path, no background

Reference: `data/a.*`, 19979 of 20000 probes received, 0 with the wrong row count.

```bash
control/shape_queue.sh 2000 64
sudo scripts/inns.sh h2 build/collector -i eth0 -o data/demo-a.csv                  # T3
sudo scripts/inns.sh h1 python3 traffic/send_probes.py --duration 20 --log data/demo-a.sent   # T4
```

While the probes run, in T5:

```bash
BPFTOOL=/usr/lib/linux-tools/6.8.0-147-generic/bpftool
sudo $BPFTOOL prog show name int_sink
sudo $BPFTOOL map dump name counters
sudo scripts/inns.sh h2 $BPFTOOL net show dev eth0
```

After Ctrl-C in T3:

```bash
.venv/bin/python analysis/check_csv.py data/demo-a
```

### 5.2 XDP pass mode vs. drop mode

Reference: `logs/4-tcpdump-pass.txt` and `logs/4-tcpdump-drop.txt`.

```bash
sudo scripts/inns.sh h2 build/collector -i eth0 -o data/demo-p.csv -p               # T3, pass mode
sudo scripts/inns.sh h2 timeout 10 tcpdump -ni eth0 -c 3 -X udp port 5000           # T5
sudo scripts/inns.sh h1 python3 traffic/send_probes.py --duration 5                 # T4
```

Expect `UDP, length 40` (8 bytes of shim and seq plus 2 x 16 bytes of hops) and 3 packets
captured. h2 also replies with ICMP port unreachable, because nothing listens on port 5000.

Then restart T3 without `-p` and repeat T5 and T4. Expect **0 packets captured**, because
XDP drops the probes before the packet tap.

### 5.3 Other traffic unaffected

Reference: `logs/5-with-xdp.txt` and `logs/5-without-xdp.txt`.

```bash
control/shape_queue.sh reset
sudo scripts/inns.sh h2 build/collector -i eth0 -o data/demo-5.csv                  # T3
```

```
mininet> h1 ping -c 20 -i 0.2 h2
mininet> h11 ping -c 20 -i 0.2 h22
mininet> h2 iperf3 -s -1 -D
mininet> h1 iperf3 -c 10.0.2.2 -t 10
```

Press Ctrl-C in T3 and run the four Mininet commands again without the collector.

### 5.4 Background sender precision

Reference: `data/m2-2.*`, edge error p99 441.65 us, 27 of 27 bursts within 2% of the target
rate, 13938 of 13938 packets received. The targets are p99 under 1 ms, within 2%, and no
sink loss.

```bash
control/shape_queue.sh reset
sudo scripts/inns.sh h22 python3 traffic/udp_sink.py --log data/demo-bg.recv        # T3
sudo scripts/inns.sh h11 python3 traffic/udp_burst.py --rate 1500 --on 0.3 --off 1.0 --dist exp --seed 1 --duration 30 --log data/demo-bg.sched --summary data/demo-bg.bsent   # T4
```

Press Ctrl-C in T3 after T4 finishes, then read the results:

```bash
grep -E 'edge_err|achieved_pps|within_2pct|^sent=' data/demo-bg.bsent
grep -E 'unique|lost_inner|sock_drops' data/demo-bg.recv
```

### 5.5 CPU pinning

Reference: `logs/m2-1-affinity.txt`. Expect `2,3` for s1 and `4,5` for s2 on every thread.

```bash
taskset -acp $(pgrep -f '^simple_switch_grpc.*--device-id 0 ' | head -1)
taskset -acp $(pgrep -f '^simple_switch_grpc.*--device-id 1 ' | head -1)
```

### 5.6 Milestone 1 main run with iperf3

`traffic/burst.py` was removed in Milestone 2, so restore a copy from git first. The switches
are now pinned, and they were not during Milestone 1, so this will not exactly match run b.

```bash
git show b28fd39^:traffic/burst.py > data/demo_burst.py
control/shape_queue.sh 2000 64
sudo scripts/inns.sh h22 iperf3 -s                                                  # T6
sudo scripts/inns.sh h2 build/collector -i eth0 -o data/demo-b.csv                  # T3
sudo scripts/inns.sh h11 python3 data/demo_burst.py --duration 65 --on 0.3 --off 1.0 --dist exp --seed 1 --log data/demo-b.sched   # T5
sudo scripts/inns.sh h1 python3 traffic/send_probes.py --duration 60 --log data/demo-b.sent    # T4
```

Press Ctrl-C in T3 after T4 finishes, then:

```bash
.venv/bin/python analysis/check_csv.py data/demo-b
.venv/bin/python analysis/analyze.py data/demo-b.csv --Q 20 --k 5 --h 10 --sched data/demo-b.sched
```

## 6. Forwarding benchmark, live

**Quick version, about 1 minute,** through s1 only:

```bash
sudo PATHS="s1" RATES="500 2500 3000" REPS=1 OUT=data/bench-demo scripts/bench.sh
.venv/bin/python analysis/bench.py data/bench-demo
```

Recorded data for these three rates, first rep: 0.17% loss at 3000 pkt/s, with delay rising
from 867 us at 2500 to 58775 us at 3000. That delay jump sets the ceiling at 2500.

**Full version, up to about 33 minutes** (the original was this staircase):

```bash
sudo OUT=data/bench-demo scripts/bench.sh
.venv/bin/python analysis/bench.py data/bench-demo
```

The benchmark removes the shaping. `gen_dataset.sh` applies it again by itself. For anything
else, run `control/shape_queue.sh 750 64`.

## 7. Stop and clean up

Type `exit` in the Mininet CLI, then:

```bash
make stop
rm -f data/demo*
rm -rf data/bench-demo
git status --short      # should be empty
```

## Troubleshooting

| Message or symptom | Fix |
|---|---|
| `need exactly one Mininet process for h2, found: none` | Mininet is not running: run section 3 |
| `make run` fails after a crash | run `make stop`, then try again |
| `build/collector missing` | run `make` |
| `demo001: exists, skipped` | use a new seed (`... 1 2`) or a different `PREFIX` |
| `simple_switch_CLI not in PATH` | activate the venv: `source ~/p4dev-python-venv/bin/activate` |
| `bpftool` fails | use the full path from 5.1; `/usr/sbin/bpftool` is a broken wrapper on WSL |
| `check_csv` fails on a new run | look at `data/demo001.check`, then run a new seed; WSL2 cannot keep Windows off the pinned cores, so close heavy programs first |
