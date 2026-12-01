# int-burst

Milestone 1 of a microburst-prediction project. The goal is a real INT telemetry path on BMv2 that produces a per-hop queue-depth time series at the sink. This milestone has no ML.

```
h1 --probe 1 kHz--> s1 ==bottleneck==> s2 --> h2 [XDP int_sink -> ring buffer -> collector -> CSV]
h11 --iperf3 on/off----^                 \--> h22
```

- **h1** sends UDP probes to h2:5000. The payload is `{u16 count, u16 rsvd}` + `u32 seq`.
- **s1 and s2** each push one 16-byte hop record in egress: swid, deq_qdepth, deq_timedelta, and the low 32 bits of egress_global_timestamp. They also fix the IPv4 and UDP lengths, recompute the IPv4 checksum, and zero the UDP checksum. MAX_HOPS is 4.
- **On h2**, XDP emits one ring-buffer record per hop and drops the probe. Use pass mode with `-p` for debugging.
- **The queue** builds in BMv2's egress queue on s1 port 3, which is rate-limited with `set_queue_rate`. No link uses tc shaping.

## Layout

| path | what |
|---|---|
| `p4/int_burst.p4` | v1model program: ipv4_lpm forwarding plus INT hop insertion |
| `topo/` | dumbbell topology and P4Runtime table entries (swid, routes) |
| `utils/` | copied from p4lang/tutorials with two small patches (see NOTICE) |
| `control/shape_queue.sh` | set_queue_rate / set_queue_depth on s1 port 3 |
| `scripts/inns.sh` | runs a command in a Mininet host's netns from any terminal |
| `scripts/sswitch_cli.sh` | simple_switch_CLI with the thrift module it is missing |
| `xdp/` | XDP sink and the record layout it shares with the collector |
| `collector/collector.c` | libbpf loader, ring buffer to CSV, counters on Ctrl-C |
| `traffic/` | probe sender and iperf3 on/off driver |
| `analysis/` | acceptance checks, burst labelling, baselines, plot |
| `tests/` | offline BMv2 pcap test of the P4 program; scorer unit test |

## Outputs per run (`data/<run>.*`)

- **`.csv`**: `ktime_ns,probe_seq,hop_index,swid,qdepth,qtime_us,egress_ts_us`. There is one row per hop per probe. `hop_index` 0 is s1. `ktime_ns` is CLOCK_MONOTONIC on h2.
- **`.meta`**: XDP attach mode, pass flag, the counters, and clock references.
- **`.sent`**: probe sender summary.
- **`.sched`**: iperf3 on/off edges, also on CLOCK_MONOTONIC.
- **`.results.json`, `.qdepth.png`**: analysis output.

## Build (no root)

```
make            # p4c, clang -target bpf, bpftool gen skeleton, collector
make venv       # .venv with numpy, pandas, matplotlib, thrift (already created)
~/p4dev-python-venv/bin/python tests/p4_offline.py    # P4 path through BMv2 pcap mode
.venv/bin/python tests/test_analyze.py
```

## Test plan

Run all commands from `~/int-burst`. These steps need sudo or the Mininet CLI, so you run them. Paste back everything marked **paste**.

One-time setup:

```
sudo apt install iperf3
source ~/p4dev-python-venv/bin/activate
BPFTOOL=/usr/lib/linux-tools/6.8.0-147-generic/bpftool   # /usr/sbin/bpftool is a broken wrapper on WSL
```

You will use several terminals. Run `cd ~/int-burst` in each, and set `BPFTOOL` in any terminal where you call bpftool.

### 0. Start the network

T1:
```
make run
```
The P4 program and table entries are loaded through P4Runtime. In the Mininet CLI:
```
mininet> pingall
mininet> h1 ping -c 3 h2
```
In another terminal, check that the switches run without per-packet logging. The command line should have no `--log-console`, `--pcap` or `--nanolog`:
```
ps -o args= -C simple_switch_grpc
```
**paste**: pingall result, and the ps line for one switch.

T2 (no sudo):
```
control/shape_queue.sh 2000 64
```

### 1. Path, swids, counters, background off

T3, the collector. Its first line reports the attach mode:
```
sudo scripts/inns.sh h2 build/collector -i eth0 -o data/a.csv
```
T4:
```
sudo scripts/inns.sh h1 python3 traffic/send_probes.py --duration 20 --log data/a.sent
```
While the probes are running, in T5:
```
sudo $BPFTOOL prog show name int_sink
sudo $BPFTOOL map dump name counters
sudo scripts/inns.sh h2 $BPFTOOL net show dev eth0
```
After T4 finishes, press Ctrl-C in T3 to get the counter summary. Then:
```
.venv/bin/python analysis/check_csv.py data/a
```
**paste**: the collector output (attach line plus counters), the sender summary, the bpftool output, and the check_csv output.

Expected results:
- every probe has 2 rows;
- hop 0 is swid 1 and hop 1 is swid 2;
- int_pkts is approximately equal to sent;
- rb_fail = 0;
- s1 qdepth p99 is close to 0.

If the attach line says `generic`, native mode failed on this veth. The reason is printed above that line, and the mode used is recorded in `data/a.meta`.

### 2. Calibrate the bottleneck (once)

The queue builds only when `probe rate < shaping rate < probe rate + burst rate`. The burst rate in packets per second is `rate_bps / (8 * len)`. The defaults are 1000 pps of probes, 2000 pps of shaping, and 12 Mbit/s at 1000 B = 1500 pps of background.

T6:
```
sudo scripts/inns.sh h22 iperf3 -s
```
T3:
```
sudo scripts/inns.sh h2 build/collector -i eth0 -o data/cal.csv
```
T5:
```
sudo scripts/inns.sh h11 python3 traffic/burst.py --duration 12 --on 1 --off 1 --log data/cal.sched
```
T4:
```
sudo scripts/inns.sh h1 python3 traffic/send_probes.py --duration 10 --log data/cal.sent
```
Then press Ctrl-C in T3 and run:
```
.venv/bin/python analysis/check_csv.py data/cal
```
Expected results:
- s1 qdepth "burst on" should reach tens of packets and hit 64;
- "burst off" should have p50 = 0;
- int_pkts should still be approximately equal to sent.

If the queue never builds, BMv2 may not keep up at 2500 pps on this machine. In that case lower both rates, for example `control/shape_queue.sh 1500 64` and `--rate 6M`. If int_pkts falls well below sent with bursts off, BMv2 itself is the bottleneck. Use a lower probe rate and note it.

**paste**: the check_csv output and the settings you ended up with.

### 3. Main run with bursts

The iperf3 server from step 2 is still running in T6.

T3:
```
sudo scripts/inns.sh h2 build/collector -i eth0 -o data/b.csv
```
T5:
```
sudo scripts/inns.sh h11 python3 traffic/burst.py --duration 65 --on 0.3 --off 1.0 --dist exp --seed 1 --log data/b.sched
```
T4:
```
sudo scripts/inns.sh h1 python3 traffic/send_probes.py --duration 60 --log data/b.sent
```
Then press Ctrl-C in T3 and run:
```
.venv/bin/python analysis/check_csv.py data/b
.venv/bin/python analysis/analyze.py data/b.csv --Q 20 --k 5 --h 10 --sched data/b.sched
```
**paste**: the collector counters, the sender summary, the burst.py last line, the check_csv output, and the analyze output. Also send `data/b.qdepth.png`.

### 4. Pass mode and tcpdump

T3 (pass mode):
```
sudo scripts/inns.sh h2 build/collector -i eth0 -o data/p.csv -p
```
T5:
```
sudo scripts/inns.sh h2 timeout 10 tcpdump -ni eth0 -c 3 -X udp port 5000
```
T4:
```
sudo scripts/inns.sh h1 python3 traffic/send_probes.py --duration 5
```
Expected results:
- "UDP, length 40": 8 bytes of shim and seq plus 2 x 16 bytes of hops.
- The hex shows count 0x0002 after the UDP header.
- The swids come in the order 2 then 1.
- h2 replies with ICMP port unreachable, because nothing listens on port 5000. That is expected.

Now restart T3 without `-p` and repeat the T5 and T4 commands. tcpdump should capture 0 packets, because XDP drops the probes before the packet tap.

**paste**: both tcpdump outputs.

### 5. Other traffic unaffected

First run `control/shape_queue.sh reset`, so this test compares with and without XDP, not shaping. With the collector running in drop mode, in the Mininet CLI:
```
mininet> h1 ping -c 20 -i 0.2 h2
mininet> h11 ping -c 20 -i 0.2 h22
mininet> h2 iperf3 -s -1 -D
mininet> h1 iperf3 -c 10.0.2.2 -t 10
```
Stop the collector with Ctrl-C and run the same four commands again. Afterwards, run `control/shape_queue.sh 2000 64` to restore the shaping.

**paste**: the ping summaries and iperf3 receiver lines from both runs.

### Stop

Type `exit` in the Mininet CLI, then run `make stop`.

## Milestone 3: learned predictors (offline)

Everything here runs on the recorded Milestone 2 runs (`data/ds*.csv`, `data/split.json`). It needs no root and no Mininet.

| path | what |
|---|---|
| `analysis/ml/features.py` | causal feature table (100 columns per probe sample) and the horizon targets |
| `analysis/ml/metrics.py` | one evaluation for baselines and models, through `analyze.score` and `telemetry_lag.lag_counts` |
| `analysis/ml/models.py`, `gru.py` | logistic regression, LightGBM, a small GRU |
| `analysis/ml/cv.py` | cross-validation on the 27 training runs, thresholds, importances, `frozen.json` |
| `analysis/ml/frozen.json` | the chosen configuration. It was committed before the test runs were read. Do not edit it |
| `analysis/ml/evaluate_test.py` | the single evaluation on the 12 test runs |
| `analysis/ml/figures.py` | figures from the result files |
| `notebooks/m3_walkthrough.ipynb` | step-by-step walkthrough (EDA, labels, features, models, evaluation) |

Setup and unit tests:
```
make venv-ml        # scikit-learn, lightgbm, CPU torch, notebook packages into .venv
for t in tests/test_ml_*.py tests/test_telemetry_lag.py; do .venv/bin/python $t; done
```

Phase C, cross-validation on the training runs only (GroupKFold by run, 5 folds). Run the steps one after the other, not in parallel: they use all cores.
```
.venv/bin/python analysis/ml/cv.py --models logreg,lgbm,gru   # out-of-fold scores -> build/ml/
.venv/bin/python analysis/ml/cv.py --perm                     # LightGBM permutation importance
.venv/bin/python analysis/ml/cv.py --summary --freeze         # data/m3-cv.json, analysis/ml/frozen.json, CV table
git add analysis/ml/frozen.json data/m3-cv.json && git commit -m "Freeze M3 configuration"
```

Phase D, the test runs. `evaluate_test.py` checks that `frozen.json` is committed and unmodified, retrains each frozen model on all 27 training runs and scores the 12 test runs. It refuses to run when `data/m3-test.json` exists; to reproduce the numbers from a clean checkout, pass `--force`.
```
.venv/bin/python analysis/ml/evaluate_test.py     # data/m3-test.json, data/m3-test.csv (the CSV is git-ignored)
.venv/bin/python analysis/ml/figures.py           # data/m3-*.png, report/m3_results.tex, report/m3_lag_results.tex, report/m3-*.png
(cd report && latexmk -pdf report.tex)
```
The PR curves stored in the committed `data/m3-test.json` are coarse at low recall (they were thinned evenly over thresholds). `metrics.pr_curve` now thins evenly in recall, so a `--force` run gives a smoother `m3-pr-curves.png`; all other numbers stay the same.

The notebook reads only the CSVs and `data/split.json`. Its last section repeats the test evaluation for logistic regression and LightGBM with the frozen settings (copied into a cell) and gets the same numbers as `data/m3-test.json`:
```
.venv/bin/jupyter-execute --inplace notebooks/m3_walkthrough.ipynb
```

## Milestone 4: priority lane and arrival-side signal

A pre-registered 2 x 2 study: probes in the data queue (fifo) or in a strict-priority queue (prio), with a queue-side or an arrival-side signal. The plan, every dated change and the results are in `SPEC.md` ("Milestone 4").

| path | what |
|---|---|
| `p4/int_burst.p4`, `control/shape_queue.sh` | two queues at s1's port, the `probe_prio` register, 32-byte hop records (wire format v2) |
| `analysis/m4/hops.py`, `truth.py` | CSV reader for both formats; ground-truth backlog, bursts and clock-offset bounds |
| `analysis/m4/holt_cv.py` | Phase 1: Holt's parameters on the Milestone 2 training runs |
| `analysis/m4/calibrate.py` | Phase 3: acceptance checks on the two calibration trials |
| `scripts/m4_campaign.sh`, `analysis/m4/seed_split.py` | Phase 4: the 60 runs, and the split by seed |
| `analysis/m4/cells.py` | one run -> signals, labels, features and scoring for its two cells |
| `analysis/m4/stalls.py`, `onset_shift.py` | stall report; onset-shift diagnostic on the calibration runs |
| `analysis/m4/crossval.py` | Phase 5: cross-validation on the training seeds and the freeze |
| `analysis/m4/frozen.json` | the frozen configuration. It was committed before the test seeds were read. Do not edit it |
| `analysis/m4/evaluate_m4.py` | the single evaluation on the 10 test seeds |
| `analysis/m4/report_m4.py`, `figures_m4.py` | tables, figures and quoted numbers for the report |

Setup is Milestone 3's (`make venv-ml` for LightGBM). Unit tests (no root, no Mininet):
```
for t in tests/test_m4_*.py tests/test_telemetry_lag.py tests/test_gen_dataset_skip.py; do .venv/bin/python $t; done
```

Phase 1, offline, on the Milestone 2 training runs:
```
.venv/bin/python analysis/m4/holt_cv.py                     # data/m4-holt-cv.json
```

Phases 3 and 4 need root and Mininet (`make run` in another terminal, nothing else busy on the machine). Each run sets the queues for its mode and reads the mode back from the switch.
```
sudo MODE=fifo DUR=60 PREFIX=cal-fifo- scripts/gen_dataset.sh 1 100
sudo MODE=prio DUR=60 PREFIX=cal-prio- scripts/gen_dataset.sh 1 100
.venv/bin/python analysis/m4/calibrate.py data/cal-fifo-100 data/cal-prio-100   # data/m4-calibration.{json,png}; exits 1 if a check fails
sudo scripts/m4_campaign.sh                                 # seeds 101-130, both modes: data/m4-{fifo,prio}-<seed>.*
.venv/bin/python analysis/m4/seed_split.py                  # data/m4-split.json
```

Phase 5 on the training seeds only. Run the steps one after the other, not in parallel: LightGBM uses all cores.
```
.venv/bin/python analysis/m4/stalls.py --part train         # data/m4-stalls-train.json
.venv/bin/python analysis/m4/onset_shift.py                 # data/m4-onset-shift.json (calibration runs)
.venv/bin/python analysis/m4/crossval.py --freeze           # data/m4-cv.json, analysis/m4/frozen.json, CV table
.venv/bin/python analysis/m4/crossval.py --table --h 25     # print a table of data/m4-cv.json again
git add analysis/m4/frozen.json data/m4-cv.json && git commit -m "Freeze M4 configuration"
```

The test seeds. `evaluate_m4.py` checks that `frozen.json` is committed and unmodified, retrains LightGBM on all training seeds and scores the 10 test seeds with the frozen thresholds. It refuses to run when `data/m4-test.json` exists; to reproduce the numbers from a clean checkout, pass `--force`. `--rehearsal` runs the same code on held-out training seeds and opens no test seed.
```
.venv/bin/python analysis/m4/evaluate_m4.py --rehearsal     # build/m4/rehearsal.json; not a result
.venv/bin/python analysis/m4/evaluate_m4.py > data/m4-test.txt   # data/m4-test.json
.venv/bin/python analysis/m4/report_m4.py                   # report/m4_*.tex, report/m4-*.png, data/m4-report.json
(cd report && latexmk -pdf report.tex)
```
`report_m4.py` reads `data/m4-test.json`; its burst figure also reads the two CSVs of test seed 111. The check without seeds 101 and 119 in `data/m4-report.json` is exploratory (not pre-registered).

## Milestone 5: the in-hand clock on fresh seeds

Pre-registered in `data/m5-prereg.md`, with three dated amendments. Milestone 4's exploration (`analysis/m4/explore_inhand.py`, `data/m4-explore.json`) is tested here on seeds no analysis had seen. The scorer counts each warning's window from the time its report is in hand. There are two campaigns:
- **Campaign A** (P1-P4): seeds 201-220, recorded on the unchanged Milestone 4 program.
- **Campaign B** (P5, P5b): seeds 231-250, recorded on a variant that also reads the arrival counter at egress.

| path | what |
|---|---|
| `p4/arr_at_egress.patch` | the variant: one more `arr_cnt` read in egress, written into the hop record's spare 16 bits (`make p4-egress`, `make run-egress`) |
| `analysis/m5/freeze.py`, `freeze_egress.py` | thresholds and LightGBM models frozen on the 27 Milestone 4 seeds (`data/m5-thresholds*.json`, `data/m5-models/` with their SHA-256). Do not edit them |
| `analysis/m5/score.py` | the scoring script. It fits and chooses nothing, and it refuses to score if a frozen file changed, a needed seed is missing, or a run was recorded by the wrong program |
| `scripts/clock_gate.py` | time-sync check, the 10-minute clock gate, and the per-run clock log (Amendment 3) |
| `scripts/m4_campaign.sh` | `CAMPAIGN=` sets the file prefix; the clock gate runs before the first run, and nothing is recorded if it fails (exit 4) |
| `analysis/ml/deadline_check.py` | exploratory: Milestone 3's in-time shares against the corrected deadline (`data/m3-deadline.json`) |
| `analysis/m5/report_m5.py` | the report's tables `report/m3_deadline.tex`, `m4_*.tex`, `m5_*.tex`, and `data/m5-report.json`, from the result files only |

Unit tests (no root, no Mininet):
```
for t in tests/test_m5_*.py tests/test_clock_gate.py tests/test_gen_dataset_clock.py tests/test_m4_campaign.py tests/test_ml_deadline.py tests/test_m4_explore.py; do .venv/bin/python $t; done
```

The freeze. It was already run and committed; these commands reproduce it.
```
.venv/bin/python analysis/m5/freeze.py            # data/m5-thresholds.json, data/m5-models/
.venv/bin/python analysis/m5/freeze_egress.py     # data/m5-thresholds-egress.json, data/m5-models/FAe_h*.txt
.venv/bin/python analysis/m5/score.py --rehearsal # build/m5/rehearsal.*: the script on the 27 freeze seeds; not a result
```

Variant tests, on an idle machine, before seed 200:
```
make p4-egress
.venv/bin/python tests/test_p4_variant.py
P4_PROGRAM=int_burst_egress ~/p4dev-python-venv/bin/python tests/p4_offline.py
P4_PROGRAM=int_burst_egress ~/p4dev-python-venv/bin/python tests/p4_timed.py
.venv/bin/python tests/test_parser.py
```

Recording needs root and Mininet, with nothing else busy on the machine. BMv2 stamps and paces packets on the realtime clock, so first pause both time syncs, and keep them paused until the last run:
```
sudo timedatectl set-ntp false
echo 0 | sudo tee /sys/module/hv_utils/parameters/timesync_implicit
```
Seed 200 is Campaign B's calibration seed and is never scored. It was recorded again as `m5b-cal2` after the clock incident of Amendment 3; the first attempt (`data/m5b-*-200.*`) stays in the repository. Run `make run-egress` in another terminal, then:
```
sudo CAMPAIGN=m5b-cal2 scripts/m4_campaign.sh 200 200
.venv/bin/python analysis/m4/calibrate.py data/m5b-cal2-fifo-200 data/m5b-cal2-prio-200 --out data/m5b-cal2-calibration
.venv/bin/python analysis/m5/score.py --seed200   # data/m5b-cal2-seed200.{json,txt}
sudo CAMPAIGN=m5b scripts/m4_campaign.sh 231 250  # Campaign B
```
Then stop the testbed, start `make run`, and record Campaign A:
```
sudo CAMPAIGN=m5 scripts/m4_campaign.sh 201 220   # Campaign A
```
If the exclusion rules drop a seed, record the next reserve seed with the same command and both bounds set to it (Campaign A: 221-230; Campaign B: 251-260, in that order). `score.py` refuses to score if a reserve seed was recorded without being needed. After the last run, restore the time syncs:
```
sudo timedatectl set-ntp true
echo 1 | sudo tee /sys/module/hv_utils/parameters/timesync_implicit
```

Scoring and the report, one step at a time:
```
.venv/bin/python analysis/m5/score.py --campaign B   # data/m5b-result.{json,txt}: P5, P5b, FA-egress - FA
.venv/bin/python analysis/m5/score.py --campaign A   # data/m5-result.{json,txt}: P1-P4
.venv/bin/python analysis/m5/report_m5.py            # report tables and data/m5-report.json
(cd report && latexmk -pdf report.tex)
```
