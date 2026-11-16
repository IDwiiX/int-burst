# Milestone 2: testbed hardening and dataset

## Context

Milestone 1 (report/report.tex, Limitations) left four open problems that make the
current data a poor basis for ML:

- **Load vs. BMv2 capacity is unknown.** The only capacity figure is a TCP run
  (~1,700–2,500 pkt/s per switch). The burst load at s1 (~2,200 pkt/s) may sit at the limit.
- **iperf3 is imprecise.** Measured ON periods were 1.58×configured + 0.16 s,
  the background reached s1 at ~1,215 pps instead of 1,500, and the TCP control
  channel crosses the congested queue.
- **BMv2 stalls.** Run b has 357 h2 arrival gaps of 5 ms or more (max 30.7 ms; I checked this on
  data/b.csv). They come before the s2 queue episodes, and nothing flags them.
- **One run, one h.** There is no multi-run dataset and no h sweep.

Outcome: a pinned and benchmarked testbed running at ≤70% of measured capacity, a
precise UDP background sender, per-probe dataset CSVs with stall flags, N seeded runs
split by run, and baseline precision/recall/lead plotted against h. No ML.

## Assumptions (please confirm or change at approval)

1. **"Own core" = one physical core per switch.** The host has 8 logical CPUs (4 cores ×
   2 HT). The sibling pairs are 0-1, 2-3, 4-5, 6-7. BMv2 is multi-threaded, so
   s1 → CPUs `2,3` and s2 → `4,5`. Probe sender → 6, burst sender → 7. Collector, sink,
   Mininet and the OS → 0-1. WSL2 has no `isolcpus`, so the pinning keeps our processes apart
   but cannot keep Windows or other processes off those cores (this goes in Limitations).
2. **Stall flags go in the derived per-probe dataset CSV, not the raw collector CSV.**
   The gap can be derived from `ktime_ns`, so collector.c stays unchanged and needs no rebuild or retest.
3. **The h sweep uses the nominal probe period** (from `.sent` `rate_target`) to convert ms to
   samples: `h_samples = round(h_ms / period_ms)`. analyze.py uses the median ktime diff, which is
   0.915 ms in run b, not 1.0, because of backlogged arrivals. I flag this but don't change analyze.py here.
4. **Labels stay at the M1 values:** Q=20, k=5, merge=50. Baselines keep thr=Q/2 and alpha=0.2.
   They have no fitted parameters, so the headline numbers are on the test split, with all-runs
   numbers alongside.
5. **Dataset size defaults: N=20 runs × 60 s, test fraction 0.3** (14 train / 6 test),
   split by seeded shuffle of run ids. Each run has its own burst-schedule seed.
6. **No new dependencies.** Senders and sink use only the stdlib. Analysis uses the existing
   .venv (numpy, pandas, matplotlib). Tests stay plain assert scripts like tests/test_analyze.py.
7. **traffic/burst.py is deleted**, not kept beside the new sender (git history keeps it for M1).

## Step order (one step per approval, I stop after each)

The benchmark needs both the pinning and the new UDP sender, so those come first.

### Step 1: Pin each BMv2 to its own core
- `topo/topology.json`: add `"cpus": "2,3"` to s1 and `"cpus": "4,5"` to s2.
- `utils/run_exercise.py`: add `"cpus"` to the existing pass-through key list (line ~103,
  next to `cpu_port`, `priority_queues`), and note the change in the file header.
- `utils/p4runtime_switch.py`: accept a `cpus` kwarg. In `start()`, prefix the command with
  `taskset -c <cpus>`. taskset execs, so `$!` is still the switch PID and
  `check_switch_started` is unaffected. Note the change in the header.
- Check: `taskset -acp $(pgrep -f 'simple_switch_grpc.*device-id 0')` shows `2,3` for every
  thread. `ps -C simple_switch_grpc` still matches. Save the output to `logs/m2-1-affinity.txt`.
- Delete the stray empty untracked file `utils/nvim p4_mininet.py` (needs your OK).

### Step 2: Persistent UDP burst sender + sink (replace iperf3)
- **Tests first:** `tests/test_traffic.py` covers schedule generation (deterministic per seed,
  exp floor, fills `duration` exactly, fixed mode), payload pack/unpack, and the sink's
  loss / per-burst counting on a synthetic seq list.
- `traffic/udp_burst.py` (h11 → h22:9000):
  - It is one process with one unconnected UDP socket. The ON/OFF schedule is drawn up front from
    `random.Random(seed)` with the same `--on/--off/--dist/--min` semantics as burst.py.
  - Edges and packets are sent at absolute `perf_counter` deadlines, with sleep then spin as in
    send_probes.py, so jitter does not accumulate.
  - Payload: `!IIQ` = seq, burst_id, tx_mono_ns, padded to `--len` (default 1000 B).
  - `--log X.sched` keeps the `t_mono_ns,state` columns, so check_csv.py `on_mask` and the
    analyze.py plot still work. It adds `planned_ns,burst_id` columns.
  - `--summary X.bsent` records sent, late, achieved pps per ON period, and edge error
    (actual − planned) p50/p99/max.
  - A constant mode (`--off 0 --on <duration>`) is used for the benchmark.
- `traffic/udp_sink.py` (h22): counts received packets by seq and burst_id, and handles SIGINT/
  `--duration`. It writes `X.recv`: received, lost, reordered, and per-burst received. This is the
  receive count M1 lacked.
- Acceptance (in Mininet, shaping reset): edge error p99 < 1 ms, achieved rate within 2%
  of target in every ON period, and sink loss 0 at 1,500 pps.

### Step 3: UDP forwarding benchmark → operating point
- `scripts/bench.sh` (sudo, run by you): run shaping reset. For each path, run a rate staircase
  (500 → 6,000 pps in steps of 500, then steps of 100 around the knee), 10 s per step, 3 reps,
  1000 B. It runs the sink and sender through `scripts/inns.sh` under taskset and writes
  `data/bench/<path>-<rate>-<rep>.{bsent,recv}`.
  - Paths: s1 only (h11 → h1, ports 1 → 2), s2 only (h22 → h2, non-INT port), both (h11 → h22).
  - Sender sanity check: the same staircase to a sink inside h11's own netns, so the sender is
    shown not to be the limit.
- `analysis/bench.py` → `data/bench/summary.json` + `bench.png` (delivered vs. offered).
  The ceiling C per switch is the highest offered rate whose median loss over the reps is below 1%.
- Choosing the operating point, written by hand to `config/testbed.env` with the reasoning
  in a comment:
  - `probe + bg ≤ 0.7·C_s1`, `R ≤ 0.7·C_s2`, and `probe < R < probe + bg` so the queue still builds.
  - Fallback if 0.7·C_s1 is too low: lower the probe rate (for example 500 Hz). Then
    h=5 ms is ~2–3 samples, and I will flag that in the sweep.
- Validation: one 60 s run at the operating point, pinned and then unpinned. Compare the stall
  count (gaps ≥5 ms) with M1's 357 and the background pps at s1 with M1's 1,215.

### Step 4: Stall flags + per-probe dataset builder
- **Tests first:** `tests/test_dataset.py` has hand-checked ktime arrays for gap/stall flags,
  including missing seqs inside a stall window, and the per-probe join of the two hops.
- `analysis/build_dataset.py <run_dir>` reuses `load_series` and `label_bursts` from
  analysis/analyze.py and writes:
  - `samples.csv`, one row per probe seq: `probe_seq, ktime_ns, filled, q_s1, qtime_s1,
    q_s2, qtime_s2, egress_ts_s1, arrival_gap_ms, stall, bg_on, in_burst`.
    `stall=1` on the probe that ends a ≥5 ms gap (arrival order at h2, `--stall-ms 5`) and on any
    filled seq inside that window.
  - `stalls.csv` (start_ns, end_ns, gap_ms, missing_seqs) and `bursts.csv` (onset, end,
    len, `stall_within_h_before` for the largest h in the sweep).

### Step 5: N seeded runs + split
- `scripts/run_one.sh <run_id> <seed>` (sudo): sources `config/testbed.env`, applies shaping,
  starts the collector (h2), sink (h22), burst sender (h11) and probe sender (h1), each under
  taskset, waits, sends SIGINT to the collector, then runs check_csv.py.
  - Output goes to `data/runs/<id>/`: `.csv .meta .sent .sched .bsent .recv`, plus `run.json`
    with seed, the config values, git commit, the affinity readback and the check_csv exit code.
- `scripts/run_dataset.sh N [first_seed]` loops over run_one.sh and then build_dataset.py.
- `analysis/split.py --test-frac 0.3 --seed 0` → `data/dataset/split.json` plus `index.csv`
  (one row per run with samples, bursts, stalls, loss, and pass/fail). Runs that fail check_csv are
  listed as excluded, not silently dropped. Tests check that the split is deterministic and
  disjoint and covers every run.
- `.gitignore`: add `data/**/*.csv`. Small json/meta files stay tracked as in M1.

### Step 6: h sweep
- **Tests first:** `tests/test_sweep.py` checks ms→samples conversion and that pooled
  (micro) counts equal the per-run sums, on two synthetic runs.
- `analysis/sweep_h.py --split test` reuses `label_bursts`, `threshold_alarms`, `ewma_alarms`
  and `score` from analyze.py. For h ∈ {5,10,20,50,100} ms and both baselines it reports:
  - pooled precision = Σtp/Σalarms, recall = Σpredicted/Σbursts, and mean lead in ms
    (pooled as Σ mean·n / Σn);
  - the per-run min/max;
  - the same numbers on the subset of bursts with no stall in the h window before onset.
- Output: `data/dataset/sweep_h.{json,csv,png}` (precision/recall vs. h and lead vs. h, one panel
  each). The plot notes that the threshold lead is bounded by h by construction (M1 lead was
  exactly h=10).

### Step 7 (only if you want it): README + report
- README: an M2 test plan section in the same paste-back format.
- Report: replace the iperf3 and capacity paragraphs in Limitations with measured numbers and add
  the sweep figure. This is a separate approval, since it rewrites M1 text.

## Critical files

Modified: `utils/p4runtime_switch.py`, `utils/run_exercise.py`, `topo/topology.json`,
`.gitignore`, `README.md` (step 7).

New: `traffic/udp_burst.py`, `traffic/udp_sink.py`, `scripts/{bench,run_one,run_dataset}.sh`,
`analysis/{bench,build_dataset,split,sweep_h}.py`, `config/testbed.env`,
`tests/test_{traffic,dataset,sweep}.py`.

Deleted: `traffic/burst.py`.

Reused unchanged: `analysis/analyze.py` (`label_bursts`, `score`, `threshold_alarms`,
`ewma_alarms`, `load_series`), `analysis/check_csv.py` (`read_kv`, `on_mask`),
`scripts/inns.sh`, `control/shape_queue.sh`, collector, P4 program.

## Verification

- Offline, by me: `.venv/bin/python tests/test_{analyze,traffic,dataset,sweep}.py`, plus
  `tests/p4_offline.py` after step 1, to confirm the switch launch change didn't affect the P4 path.
- Live, by you (sudo/Mininet), pasting back output:
  - step 1: affinity readback;
  - step 2: sender acceptance numbers;
  - step 3: bench summary and validation stall counts;
  - step 5: `index.csv` and check_csv pass count.
- I will only report a test as passing after running it. Live results are yours to paste;
  I won't infer them.
- No commits until you ask. No pushes, ever.

## Note on SPEC.md

Plan mode only lets me write this file. On approval I'll copy this plan to `SPEC.md` in the repo
before starting step 1.

## Changes after approval (2026-11-03, at the user's request)

- Stall flags and the h sweep live in `analysis/analyze.py` (`flag_stalls`, `stall_before`,
  `h_samples`, `pool`, `sweep_h`; `--stall-ms`, `--samples`, `--h-sweep`, `--split`), not in
  separate `build_dataset.py` / `sweep_h.py`.
- `scripts/gen_dataset.sh` replaces `run_one.sh` + `run_dataset.sh` and writes a flat
  `data/<PREFIX><seed>.*` set per run plus a `.run` record (not `data/runs/<id>/`).
- `analysis/split.py` writes `data/split.json` (train / test / excluded); no `index.csv`.
- The background sender is `traffic/udp_burst.py` (Step 2); no separate `burst_udp.py`.
- check_csv splits probe loss by s1's queue state at enqueue: non-full loss <= 1%,
  total <= 10% (2026-11-04).
- Stall = arrival gap beyond the expected spacing by >= 4 ms (dropped probes are
  not stalls); equal to the 5 ms rule at 1 kHz without loss (2026-11-04).
- Workload (2026-11-04): probes 500 Hz, R = 750, three background flows from one
  sender (ON lognormal median 100 ms sigma 1.0 in [10 ms, 2 s], OFF Exp(0.5 s),
  rate U(90, 300) per ON). Predicted with analysis/fluid.py (data/fluid/).
- Dataset: 40 runs x 90 s, seeds 1-40, split by run with split.py (seed 0, 30% test).

---

# Milestone 4: "Sense the wave, not the crowd" (pre-registration, 2026-11-15)

This section was committed before any Milestone 4 code or data. Nothing in it
changes after the campaign (Phase 4) starts without a dated note under
"Changes after pre-registration" saying what changed and why.

## Question

In Milestone 2 the probes ride in s1's FIFO, so a probe reporting depth 20
waits about 13 samples and only 16% of EWMA+slope's predicted bursts were
warned in time. Milestone 3 showed a better F1 does not fix this. Milestone 4
tests whether the warning arrives in time when (a) probes stop waiting in the
congested queue and (b) arrivals are sensed instead of queue depth.

2 x 2 design, same seeds in both campaigns:

| | queue-side signal | arrival-side signal |
|---|---|---|
| **FIFO** (probes in the data queue) | cell FQ | cell FA |
| **prio** (probes in a strict-priority queue) | cell PQ | cell PA |

Every probe carries both signals, so two recording campaigns (FIFO, prio) give
all four cells. The Milestone 2 test runs are not evaluated again.

## What was verified first (Phase 0, BMv2 1.15.6-0bf80968, p4c 1.2.5.17)

- `--priority-queues N` after `--`; `standard_metadata.priority` picks the
  queue; the highest value is served first (`simple_switch.h:34`,
  `queueing.h:574`, `v1model.p4:102-104`).
- Rate and depth are per priority queue, each queue with its own pacer; there
  is no port-level limiter (`queueing.h:534, 657-667, 764-767`).
- `enq_qdepth`, `deq_qdepth`, `deq_timedelta` describe the packet's own
  priority queue (`simple_switch.cpp:411-413, 660-665`).
- Registers work in ingress and egress and are writable over Thrift
  (`v1model.p4:281-345`, `docs/simple_switch.md:931-945`).

## Invariant (corrected)

The original reasoning ("background gets 250 pkt/s in both modes, so data delay
is comparable") was wrong. What holds: with the prio data queue paced at
SHAPE_RATE - PROBE_RATE = 250 pkt/s, the backlog in packets of the queue that
holds data follows the same path in both modes, because it grows at
(background rate - 250) in each. Delay does not match: it is backlog/750 in
FIFO and backlog/250 in prio (3x).

Measured on the real switch (500 pkt/s probes + 550 pkt/s data for 150 ms):
peak depth 45 (FIFO) vs 44 (prio); max data delay 59.6 ms vs 177.5 ms; data
service during the burst 395 vs 250 pkt/s; probe own delay up to 60.1 ms vs
median 0.115 ms.

Queue settings (control/shape_queue.sh, s1 port 3, started with 2 queues):

| | queue 0 (data; probes too in FIFO) | queue 1 (probes in prio) | `probe_prio` register |
|---|---|---|---|
| MODE=fifo | rate 750, depth 64 | rate 750, depth 64 (unused) | 0 |
| MODE=prio | rate 250, depth 64 | rate 0 = unlimited, depth 64 | 1 |

The register defaults to 0 (FIFO). After setting it, gen_dataset.sh reads it
back over Thrift, writes the value read to `.run`, and aborts if it does not
match MODE. Every `set_queue_*` command is logged into `.run`. Probe-queue
drops are counted per run from switch registers (expected 0 in prio).

## Ground truth (same labels for all four cells)

Backlog W(t) = depth of the queue that holds data, on s1's clock, resampled to
a 2 ms grid. FIFO: the probes' own `deq_qdepth` at their `egress_ts`. Prio:
`last_data_qdepth` at `last_data_ts`. A burst is W >= 20 for >= 10 ms, with
gaps < 100 ms merged. Deadline = onset time.

(In FIFO the last-data registers go stale once data stops leaving: measured
833 ms stuck at depth 30. That is why FIFO uses the probes' own depth.)

## Wire format v2

Probe payload: `int_shim {u16 count, u16 version = 2}`, `u32 seq`,
`u64 send_ns` (sender CLOCK_MONOTONIC), then `count` hop records, newest
first. MAX_HOPS = 4. Version 0 is the Milestone 1-3 format (u32 seq, 16-byte
hops); the P4 program adds hops only to version-2 probes, and the XDP sink and
collector parse both.

Hop record v2, 32 bytes, big-endian, in this order:

| offset | size | field | meaning |
|---|---|---|---|
| 0 | 1 | swid | switch id |
| 1 | 1 | flags | bit 0 = the probe's own queue (1 = priority queue) |
| 2 | 2 | qdepth | probe's own `deq_qdepth`, packets |
| 4 | 4 | qtime | probe's own `deq_timedelta`, us |
| 8 | 4 | egress_ts | probe's `egress_global_timestamp[31:0]`, us |
| 12 | 4 | ingress_ts | probe's `ingress_global_timestamp[31:0]`, us |
| 16 | 4 | arr_cnt | non-probe packets that entered ingress toward the probe's egress port, read at the probe's ingress |
| 20 | 2 | last_data_qdepth | `deq_qdepth` of the last non-probe packet out of this port |
| 22 | 2 | spare | 0 |
| 24 | 4 | last_data_qtime | its `deq_timedelta`, us |
| 28 | 4 | last_data_ts | its `egress_global_timestamp[31:0]`, us |

Total 1+1+2+4+4+4+4+2+2+4+4 = 32 bytes. Narrowed against v1: swid 32 -> 8
bits, depths 32 -> 16 bits (BMv2 depth is 19 bits; ours is at most 64).

## Clocks and scoring

- BMv2 us timestamps -> collector clock with a per-switch, per-run offset: the
  minimum of (collector receive time - switch time) over the run, with u32
  wraparound handled.
- Samples are probes in send order (2 ms nominal). Alarm time = collector
  receive time of the probe that raised it. Mininet hosts share one kernel
  clock, so receive time - `send_ns` is the true one-way delay.
- One scorer for everything (`telemetry_lag.lag_score`): an alarm counts if
  its probe was sent outside a burst; it is a true positive only if the next
  onset is within h after its send time and its report is in hand before that
  onset. It reports lag-adjusted precision, recall and F1, in-time share
  (bursts warned in time / bursts with an alarm in the window), and lead after
  lag in ms.

## Signals and predictors

- Queue-side scalar: W as each probe reports it (FIFO: own `deq_qdepth`;
  prio: `last_data_qdepth`), plus the matching delay.
- Arrival-side scalar: virtual backlog V, from consecutive probes' `arr_cnt`
  and `ingress_ts`: V <- clip(V + arrivals - 250 pkt/s x dt, 0, 64). Plus the
  arrival rate itself.
- Predictors in each cell: EWMA+slope (alpha = 0.2 as in Milestones 2-3),
  Holt's linear method (alpha, beta fixed in Phase 1 on the Milestone 2
  training runs), LightGBM (Milestone 3's frozen hyperparameters per h,
  retrained on the Milestone 4 training seeds with that cell's features).
  A steady-state constant-velocity Kalman filter is an alpha-beta filter,
  which is Holt's method with trend gain alpha x beta, so it is not run
  separately.
- Horizons h = 5, 10, 25 samples; h = 10 (20 ms) is the primary one for the
  hypothesis verdicts.
- Alarm thresholds (the level the forecast must reach for the baselines, the
  score threshold for LightGBM) are chosen per cell and h by GroupKFold by seed
  on the 20 training seeds to maximise lag-adjusted F1. Everything is then
  frozen in `analysis/m4/frozen.json`, committed, and evaluated once on the 10
  test seeds.
- Pre-registered ablation: arrival-side LightGBM at h = 10 with rate features
  only (no virtual backlog and nothing derived from it), in both transports,
  to show whether the gain comes from the rate or from rebuilding the queue.

## Data

- Calibration (Phase 3): two 60 s trials on one seed, one per mode.
  Acceptance:
  - prio: probes' own queueing delay has a median under 1 ms while W >= 20;
  - `last_data_qtime` tracks the data queue (plot for both modes);
  - the rate computed from `arr_cnt` matches the background sender's log
    within 5%;
  - burst counts on the ground truth within +-15% between modes;
  - at least 85% of onsets matched across modes within 20 ms, aligned on the
    background sender's start time;
  - 0 ring-buffer failures, and the Milestone 2 probe-loss rules pass.
  If a check fails, stop. If counts pass but onsets fail, stop and show it.
- Campaign (Phase 4): seeds 101-130, 90 s each, both modes: 60 runs.
- Split by seed: a seed is in train in both modes or in test in both
  (20 train, 10 test). Milestone 2's exclusion rule (check_csv) applies; if
  either run of a seed fails, both are excluded.

## Hypotheses (tested, not assumed; verdicts at h = 10 on the test seeds)

- **H1** The priority lane recovers most of the lost lead: with the
  queue-side signal, in-time share and lag-adjusted F1 are higher in prio (PQ)
  than in FIFO (FQ) for each predictor, and the in-time share in PQ is at
  least 50%.
- **H2** The arrival-side signal warns earlier but with more false alarms:
  within each transport, the arrival-side cell has a larger median lead after
  lag and a lower lag-adjusted precision than the queue-side cell.
- **H3** LightGBM's advantage over the baselines (its lag-adjusted F1 minus
  the better baseline's) is larger on the arrival-side signal than on the
  queue-side signal, within each transport.
- **H4** The arrival-side gain (arrival-side minus queue-side lag-adjusted F1,
  same predictor) is larger in prio than in FIFO, because in FIFO `arr_cnt` is
  read at the probe's ingress and then waits in the same queue.

If a hypothesis fails, the report says so plainly.

## Outputs

The 2 x 2 table (lag-adjusted F1, in-time share, median lead after lag in ms,
alarms per minute), lead-time distributions, one burst plotted in all four
cells, and a Milestone 4 section in report.tex (motivation, design, invariant,
results, limitations) using numbers from the result files only.

## Phases

0. Verify BMv2 behaviour and plan (done).
1. Offline: Holt next to EWMA+slope, cross-validated on the 27 Milestone 2
   training runs; one lag-adjusted scorer.
2. Data plane and collector: P4 registers and v2 hops, probe sender, XDP sink,
   collector, offline tests.
3. Testbed and calibration (sudo steps run by the user).
4. Campaign (run by the user).
5. Analysis, freeze, one test evaluation.
6. Report and README.

## Phase 1 result (2026-11-15, before any Milestone 4 data)

Holt's (alpha, beta), picked per horizon on the 27 Milestone 2 training runs
to maximise pooled lag-adjusted F1 (`analysis/m4/holt_cv.py`,
`data/m4-holt-cv.json`): h = 5: (0.7, 0.5); h = 10: (0.5, 0.3); h = 25:
(0.5, 0.2). These are the values Milestone 4 uses in every cell.

## Phase 3 result (2026-11-16, calibration, before the campaign)

Two 60 s trials, seed 100, one per transport (`data/cal-fifo-100.*`,
`data/cal-prio-100.*`; `analysis/m4/calibrate.py`, `data/m4-calibration.json`
and `.png`). All six acceptance checks pass:

- mode: the register read back and the hop flags match in both trials;
- probe lane: in prio the probes' own queueing delay has a median of 0.122 ms
  while the backlog is >= 20 (52.7 ms in fifo);
- arrivals: `arr_cnt` is 1.6% above the sender's log in both modes (limit 5%);
- bursts: 32 in each mode; 30 of 32 onsets match within 20 ms (94%, limit 85%);
- recording: no ring-buffer failures, check_csv passes, no probe dropped at
  s1's queue in prio.

Reported without a verdict: send-to-sink delay min / median / p99 of 2.605 /
5.829 / 90.051 ms in fifo and 2.519 / 4.229 / 8.586 ms in prio; the clock
offset bounds are 1.80 and 1.82 ms apart; the data's delay per packet of
backlog met on arrival is 1.36 ms in fifo (1/750 pkt/s = 1.33) and 4.08 ms in
prio (1/250 pkt/s = 4.00). s1 dropped 374 data packets and 279 probes in fifo
(653 together) and 647 data packets and no probe in prio.

## Phase 4 result (2026-11-16, campaign, before any analysis)

60 runs (`data/m4-fifo-<seed>.*`, `data/m4-prio-<seed>.*`), recorded between
11:28 and 13:05 from commit 18d63c4 with a clean tree. The mode read back
matches in all 60. 57 runs pass.

- fifo: all 30 pass. Probe loss 0.20% to 1.02% in total and at most 0.30% with
  the queue not full (limits 10% and 1%).
- prio: 27 pass, each with no probe lost at all. Seeds 102, 109 and 123 fail
  the rule added on 2026-11-15: s1 dropped 12, 29 and 6 probes at the priority
  queue. gen_dataset.sh does not run check_csv on a run that has already
  failed, so these three have no `.check` file.
- Split (`data/m4-split.json`): seeds 102, 109 and 123 are excluded in both
  transports. All three were training seeds, so there are 17 training seeds
  and the 10 test seeds drawn before the campaign. Nothing is redrawn. Where
  this file says "the 20 training seeds", it is now these 17.

What the three failed runs show (their data is not used any further). The
losses sit in one or two short windows per run: 51.9-56.4 s in 102, 49.1-49.8 s
and 62.25 s in 109, 61.24-61.28 s in 123. In those windows the priority queue,
which has no rate limit, held up to 63 or 64 probes and a probe waited up to
157, 189 and 174 ms in it. The sink misses 392, 106 and 6 probes: 334, 55 and
0 never reached s1's ingress counter, 12, 29 and 6 were dropped at its queue,
and 46, 22 and 0 were lost after s1. Probes lost on both sides of s1 while a
queue with no rate limit backs up look like the machine not keeping up for a
moment, not like the experiment's own queueing; that reading is not tested.

One kept run has the same pattern without a drop: prio seed 114 (training).
From 84.9 to 85.9 s its priority queue reached 54 and a probe waited up to
170 ms (474 probes, 1.05% of the run, at depth 5 or more). It passes the
registered rule and stays in (decided by the user, 2026-11-16). In the other
26 kept prio runs the priority queue never held more than 18 probes (`.check`,
"hop 0 swid 1 qdepth").

Limitations of this campaign:

- 3 of the 30 prio runs dropped probes at the priority queue, and one more
  (seed 114) queued 54 probes there for about 1 s. All four look like host
  stalls. The priority lane was "probes do not wait" in 26 of 30 runs, not in
  all of them.
- The zero-probe-drop rule exists only in prio. In fifo a stall looks like
  ordinary queueing and the probes it drops pass as full-queue loss, so the
  rule can only catch stalls in prio runs: a fifo run with the same stall is
  kept. All three excluded seeds were training seeds, so the test comparison
  is untouched by the exclusions. Whether the kept runs of one transport hold
  more stall time than the other's is what the stall report below is for.

## Changes after pre-registration

All dated before the campaign (Phase 4) and before any Milestone 4 data other
than a 10 s FIFO smoke run (seed 99, not kept).

**2026-11-15, clock offset is bounded, not assumed.** The pre-registered
offset, min(collector receive time - switch egress time), assumes a zero delay
from the switch's egress to the sink for the fastest probe. That delay is not
zero (the smoke run showed a median send-to-sink delay of 3.8 ms with about
0.3 ms of queueing), so every lead would look better by that floor. Probes now
carry their send time, which bounds the offset from both sides, per switch and
per run (offset = collector clock - switch clock):

    max(send_ns - ingress_ts)  <=  offset  <=  min(sink receive time - egress_ts)

Deadlines (onsets on s1's clock) are converted with both ends, and every
lag-adjusted metric (precision, recall, F1, in-time share, lead after lag) is
reported at both. The lower end puts the deadlines earliest and is the
pessimistic one. A hypothesis verdict counts only if it holds at both ends.
Thresholds are chosen in cross-validation at the lower (pessimistic) end.

**2026-11-15, alarm episodes.** "Alarms per minute" counts alarm samples (one
per probe whose forecast fires outside a burst), as in Milestones 2 and 3; it
is kept for comparison. Added next to it: alarm episodes per minute, where
alarm samples less than 100 ms apart are merged (the rule used for bursts).

**2026-11-15, calibration details.** Calibration seed: 100, the same seed in
both modes (outside 1-40 and 101-130). check_csv's rule is the same in both
modes: in prio the probes never meet a full queue, so any probe loss is host
loss, which is what the 1% rule is for. Added: in prio, probe-queue drops at
s1 (probe_in - probe_out over the run) must be 0. The calibration summary also
reports the send-to-sink delay per mode (min, median, p99): in prio that floor
is the lag that remains.

The notes below are dated after the two calibration trials (seed 100) and
before the campaign.

**2026-11-16, the split is drawn before the campaign.** The pre-registration
says 20 training and 10 test seeds but not how they are drawn. Rule
(`analysis/m4/seed_split.py`): shuffle seeds 101-130 with Python's
`random.Random(0)`, the first 10 are test, as in Milestone 2. That gives the
test seeds 101, 104, 106, 108, 111, 115, 118, 119, 127, 130; the other 20 are
training seeds. The assignment depends on nothing but the seed list. A seed
whose fifo or prio run is missing, was recorded in the wrong mode or fails
check_csv is excluded in both modes and leaves its side; nothing is redrawn.

**2026-11-16, campaign order.** `scripts/m4_campaign.sh` records the two runs
of a seed back to back, fifo first for odd seeds and prio first for even
seeds, so that slow drift of the machine over the campaign does not line up
with the transport.

**2026-11-16, onset times differ a little between the transports.** In the
calibration the matched onsets are a median of 2.3 ms earlier in fifo than in
prio (from 18.3 ms earlier to 7.7 ms later), and the two unmatched onsets are
the same two bursts, 34 and 36 ms earlier in fifo. The two ground truths are
not sampled alike: in fifo the backlog is read by every probe and includes the
queued probes, in prio it is written by every departing data packet (one per
4 ms while there is a backlog). Each cell is still scored against the onsets
of its own run, as pre-registered. Added to the outputs, without a verdict
rule: the paired onset difference fifo - prio over the campaign seeds, so the
lead differences behind H1 and H4 can be read against it.

**2026-11-16, H1 must also hold with the fifo onsets moved later.** This
replaces "without a verdict rule" in the note above; it is written before the
campaign. The onset shift biases only comparisons across transports. H2, H3
and H4 compare cells within one transport, which share the same onsets, so
the shift mostly cancels there. H1 compares fifo with prio: the fifo onsets
come earlier, so fifo leads look shorter and the priority lane looks better
than it is. Rule for H1:

- Per seed, the shift is the median of (prio onset - fifo onset) over the
  onsets matched across the seed's two runs, matched as in the calibration
  (one to one within 20 ms, on time since the background sender's start, with
  the midpoint of the clock offset bounds). It is signed and not rounded to
  the 2 ms grid. A seed with no matched onset takes the median shift of the
  other seeds of its side (train or test).
- The fifo queue-side cell is scored twice on the test seeds: against its own
  onsets, and against its own onsets moved by that seed's shift. Only the
  deadlines move; the burst labels, the predictors and the frozen thresholds
  stay as they are.
- H1 counts only if it holds both ways and, as already registered, at both
  clock-offset bounds (four scorings of the fifo cell, two of the prio cell).

Also registered, as a diagnostic that changes nothing whatever it shows: after
the campaign, the two explanations of the shift are tested on the calibration
runs (seed 100). If the shift comes from about one extra packet in the fifo
count (the queued probes), shift x ramp slope at the onset (pkt/s above 250)
is roughly constant, about one packet. If it comes from the 4 ms update
interval of the prio ground truth, the shift stays under about 4 ms whatever
the slope. The report says which one fits.

The notes below are dated after the campaign and before any analysis. No run's
CSV had been read for a result. Of the test seeds, only the recording checks
(`.run`, `.check`, `.sent`) had been looked at, for the Phase 4 result above.

**2026-11-16, stall report (reporting only; it changes no result).** Stall
time per transport in the kept runs, defined the same way in both. Milestone
2's stall sample (an arrival gap at the collector 4 ms longer than the probe
spacing) does not mean the same thing in both transports: in fifo the data
packets between two probes stretch the gap, and in the fifo calibration trial
(seed 100) 31 of the 77 flagged gaps would not be flagged without that
stretch; in prio nothing does that. So the report uses gaps in s1's departures
while its queue holds a probe:

- For consecutive received probes i, j (send order) at s1: gap = egress time
  of j - egress time of i; held = min(gap, j's own queueing delay), the part
  of the gap that j spent waiting in s1's queue.
- Explained = the time s1's pacing needs for what it served from the probes'
  queue in between: (data packets counted by `arr_cnt` between i and j + the
  probes from i to j) / 750 pkt/s in fifo, 0 in prio (the priority queue has
  no rate limit). Probes missing between i and j are counted as served, which
  can only make a fifo stall smaller.
- A stall is held - explained >= 4 ms (Milestone 2's limit). The stall time of
  a run is the sum of held - explained over its stalls.

Reported per run and per transport (ms, share of the recorded time, number of
stalls), train and test apart. What it does not see: a stall after s1's
dequeue (s1's output, s2, the sink) and, while the fifo queue is backlogged, a
stall before s1. On the test seeds the per-seed paired difference fifo - prio
of the stall time gets the bootstrap interval defined in the next note; if
that interval excludes 0, one transport's test runs have clearly more stall
time and the report says so next to H1.

**2026-11-16, what "holds" means.** A hypothesis was to "hold" on the pooled
test numbers. Now each comparison of a hypothesis is also taken per seed: the
metric is computed on each of the 10 test seeds alone, the difference is
paired within the seed, and the mean difference is reported with a percentile
bootstrap 95% interval (10,000 resamples of the seeds, `numpy` generator
seeded with 0). A comparison is supported only if its interval excludes 0 on
the hypothesised side. A hypothesis is supported only if every one of its
comparisons is, at both clock-offset bounds; the report lists the comparisons
one by one, so partial support is visible.

- H1, per predictor: in-time share PQ - FQ > 0 and lag-adjusted F1 PQ - FQ
  > 0, with both onset versions of the fifo cell (own and shifted) at both
  bounds; and the pooled in-time share in PQ >= 50% as registered.
- H2, per transport and predictor: median lead after lag, arrival-side -
  queue-side > 0; lag-adjusted precision, arrival-side - queue-side < 0.
  ("Per predictor" is this note's reading; the registered text names only the
  cells.)
- H3, per transport: (LightGBM's lag-adjusted F1 - the better baseline's) on
  the arrival side minus the same on the queue side > 0. The better baseline
  of a cell is the one with the higher pooled lag-adjusted F1 on the test
  seeds at the lower bound.
- H4, per predictor: (PA - PQ) - (FA - FQ) of the lag-adjusted F1 > 0.

Per seed, F1 is 0 when the seed has bursts and precision or recall is 0 or
has no alarm to be computed from. A seed is left out of a comparison when the
metric does not exist for it in either cell (no burst; precision without an
alarm; in-time share or lead without a predicted burst); the number of seeds
used is reported, and a comparison with fewer than 5 seeds is not supported.

**2026-11-16, Phase 5 details the pre-registration left open.** Fixed here,
before any cross-validation.

- Samples are the probes sent (45000 per run), in send order. A probe that
  did not arrive holds the previous sample's values, raises no alarm and is
  not a training row.
- Scoring is in ms with `telemetry_lag.lag_score`: an alarm is sent at its
  probe's `send_ns`, its lag is collector receive time - `send_ns`, the
  deadlines are the onsets moved to the collector clock with one of the two
  offset bounds, and h samples are h x 2 ms. An alarm counts if its probe was
  sent outside the bursts as placed with the same bound. Alarm episodes per
  minute merge alarm samples sent less than 100 ms apart.
- Virtual backlog: V = 0 at the first probe; between consecutive received
  probes V <- clip(V + arrivals - 250 pkt/s x dt, 0, 64), arrivals from
  `arr_cnt` and dt from `ingress_ts`. Arrival rate = arrivals / dt.
- Baselines on a cell's scalar x (W as reported, or V): EWMA+slope alarms
  when e + h x slope >= level with slope > 0; Holt when level_t + h x trend
  >= level with trend > 0. The level is the threshold, chosen among 1..64.
- LightGBM features are functions of the cell's two signals only. For a
  signal, the block is: lags 0..19; EWMA at alpha 0.1, 0.2, 0.5 with their
  one-step slopes; least-squares slope over 5, 10, 20 samples; rolling mean,
  std, max over 10 and 50 samples (35 columns, Milestone 3's for s1's depth).
  Queue-side
  cell: block(W) + samples since W >= 20 (capped at 1000) + block(matching
  delay in ms). Arrival-side cell: block(V) + samples since V >= 20 +
  block(arrival rate). Ablation: block(arrival rate) alone. Milestone 3's s2
  columns and its collector-side columns (arrival gap, missing probes, stall)
  are not used: in fifo they carry the queue's state into the arrival-side
  cell.
- LightGBM target: an onset within (send time, send time + h x 2 ms], onsets
  at the lower offset bound; rows are received probes sent outside bursts.
  Milestone 3's frozen settings per h (leaves, learning rate, rounds); the
  score threshold is chosen among the levels at which 0.01% to 30% of the
  out-of-fold rows alarm.
- Cross-validation: GroupKFold by seed, 5 folds over the 17 training seeds,
  the same folds in every cell. In the cross-validated table each fold is
  scored with the threshold chosen on the other four (LightGBM: on their
  out-of-fold scores). The frozen threshold is the one chosen on all 17, at
  the lower offset bound; ties go to the lower threshold.

**2026-11-16, result of the onset-shift diagnostic (calibration runs, seed
100; `analysis/m4/onset_shift.py`, `data/m4-onset-shift.json`).** Neither
explanation fits. Over the 30 matched onsets the shift prio - fifo has a
median of +2.3 ms but scatters from -7.7 to +18.3 ms. The count explanation
asks for about one packet at every onset: shift x slope has a median of 0.55
packets with quartiles -0.09 to 0.84, and the best fit is 0.38 packets. The
update-interval explanation asks for shifts between 0 and 4 ms: 33% of the
onsets are there (50% within +-4 ms). The residual is 4.95 ms RMS with the
count fit, 5.10 ms with a constant shift and 5.62 ms with no shift at all, so
most of the difference between the two ground truths is scatter of about
5 ms that neither explains. As registered, this changes nothing: H1 is still
scored with the fifo onsets as they are and moved by each seed's median shift.

## Phase 5, cross-validation and freeze (2026-11-16, training seeds only)

`analysis/m4/crossval.py` on the 17 training seeds, 5 folds by seed, each fold
scored with the threshold picked on the other four; `data/m4-cv.json`;
frozen in `analysis/m4/frozen.json` before any test seed was read. Lag-adjusted
F1 at h = 10, lower offset bound (upper bound in brackets):

| | queue-side | arrival-side |
|---|---|---|
| **fifo**, EWMA+slope | 0.001 (0.000) | 0.000 (0.000) |
| **fifo**, Holt | 0.004 (0.000) | 0.000 (0.000) |
| **fifo**, LightGBM | 0.001 (0.000) | 0.000 (0.000) |
| **prio**, EWMA+slope | 0.711 (0.712) | 0.752 (0.764) |
| **prio**, Holt | 0.715 (0.710) | 0.747 (0.736) |
| **prio**, LightGBM | 0.735 (0.727) | 0.769 (0.770) |

Ablation at h = 10, arrival rate alone: 0.000 in fifo, 0.570 (0.561) in prio.

What the fifo row means. With the registered scorer an alarm is a true
positive only if it is sent within h of the onset and in hand before it. In
fifo a probe sent in the last 20 ms before the queue reaches 20 is still in
that queue at the onset: the last probe sent before an onset takes a median of
30.5 ms to be in hand (3.1 ms in prio). Counting the bursts for which any
probe at all was sent in the window and was in hand in time gives the ceiling
of the lag-adjusted recall, whatever the predictor:

| | h = 5 | h = 10 | h = 25 |
|---|---|---|---|
| fifo | 0 of 540 | 2 of 540 (0 at the upper bound) | 536 of 540 |
| prio | 519 of 524 | 520 of 524 | 521 of 524 |

So at the primary horizon the fifo cells cannot score, by the arithmetic of
the queue (20 packets at 750 pkt/s are 26.7 ms, more than the 20 ms horizon),
not by any weakness of a predictor. Consequences, stated before the test:

- H1 at h = 10 is decided by this ceiling. It measures that the fifo lane
  cannot deliver a 20 ms warning at all, not how much lead a predictor loses.
- The fifo thresholds at h = 5 and 10 are not meaningful: every threshold
  scores 0 at h = 5 (the tie rule then takes the lowest one, 1), and at h = 10
  the choice hangs on the two bursts above, both in one fold. The fifo alarm
  rates at these horizons mean nothing.
- H2 and H4 compare, in fifo at h = 10, two cells that are both at 0.
- At h = 25 both transports can warn (fifo queue-side 0.496 to 0.519, prio
  0.775 to 0.803, lower bound), so that horizon is where fifo and prio can be
  compared as predictors. It is a secondary horizon in the pre-registration.

Nothing is changed here: the frozen file follows the registered rule as it
stands.

**2026-11-16, amendment after the cross-validation, before any test seed is
read (decided by the user).** It uses the training seeds only: their
cross-validation showed that the fifo ceiling at h = 10 is 2 of 540 bursts, so
h = 10 cannot compare predictors across transports. Nothing registered is
dropped; h = 10 is still reported.

1. *The ceiling is a result of its own for H1, free of any predictor.* On the
   test seeds: the share of bursts for which some received probe, sent outside
   a burst within the h-window before the onset, is in hand before the onset.
   Per transport, at h = 5, 10 and 25, at both clock-offset bounds and with
   both onset versions of the fifo runs (own, and moved by the seed's shift).
   The per-seed paired difference prio - fifo gets the bootstrap interval of
   the note 'what "holds" means'.
2. *h = 25 is the horizon for comparing predictors across transports:* H1
   with predictors (in-time share and lag-adjusted F1, PQ - FQ, per predictor,
   both onset versions, both bounds) and H4. The pooled in-time share of PQ
   >= 50% is a statement about PQ alone and stays at h = 10; it is also given
   at h = 25. H1 is reported in two parts, each with its own verdict: the
   ceiling (item 1, at h = 10), and the predictors at h = 25.
3. *Within a transport (H2, H3):* prio at h = 10 as registered, and both
   transports at h = 25. Each (transport, h) gets its own verdict. The
   ablation follows the same rule: arrival rate alone in prio at h = 10 as
   registered, and in both transports at h = 25 (the h = 25 ablation is added
   here).
4. *The fifo cells at h = 5 and 10* (FQ, FA and the fifo ablation at h = 10)
   report the ceiling. Their predictor metrics, thresholds and alarm rates are
   "n/a (no in-time warning possible)": no threshold is chosen or frozen for
   them and no model is fitted. The tie-broken numbers of the first freeze are
   withdrawn; they stay in the history (commit f1a69eb).

`analysis/m4/frozen.json` is frozen again under this note. For every cell and
horizon that keeps its predictors the thresholds are those of the first
freeze: the rule that chose them has not changed.

**2026-11-16, four changes to the verdict rules, before any test seed is read
(decided by the user).** They replace the matching sentences of the two notes
above ('what "holds" means' and the amendment after the cross-validation).

1. *H3's better baseline is chosen on the training seeds.* Per cell and
   horizon it is the baseline (EWMA+slope or Holt) with the higher
   cross-validated lag-adjusted F1 at the lower offset bound, and it is frozen
   in `analysis/m4/frozen.json`. Nothing is chosen on the test seeds.
2. *"PQ's pooled in-time share >= 50% at h = 10" is a verdict of its own for
   H1*, at h = 10 next to the ceiling, per predictor and at both bounds. It is
   not part of the h = 25 verdict.
3. *H2 and H4 are reported per predictor* and each is supported only if it
   holds for all three predictors (H2: in each (transport, h) on its own).
4. *H1 with predictors at h = 25 follows the rule of the ceiling:* it must
   hold with both fifo onset versions and at both clock-offset bounds. It is
   also shown per predictor and supported only if it holds for all three.

H1 therefore has three verdicts: the ceiling at h = 10, PQ's in-time share at
h = 10, and the predictors at h = 25. The rate-only ablation at h = 25 stays.

## Phase 5 test result (2026-11-16)

One run of `analysis/m4/evaluate_m4.py` on the 10 test seeds (318 bursts in
fifo, 313 in prio, 15 min per transport), with `analysis/m4/frozen.json` as
committed in 62fbb75. Output: `data/m4-test.json` and the printed report
`data/m4-test.txt` (commit 6465ee8). The results are accepted as they are
(decided by the user); no verdict is changed and nothing is rerun.

Verdicts as computed. Each line gives the range of the mean per-seed paired
difference over the verdict's comparisons (two clock-offset bounds; for H1
also the two fifo onset versions) and the envelope of their bootstrap 95%
intervals; a verdict is supported only if every interval excludes 0 on the
hypothesised side.

| verdict | result | comparisons |
|---|---|---|
| H1 ceiling, h = 10 | **supported** | ceiling share prio - fifo: +0.978 to +0.984 [+0.959, +0.994] |
| H1 PQ in-time share >= 50%, h = 10 | **supported** (all three predictors) | pooled share: EWMA+slope 0.939 to 0.952, Holt 0.930 to 0.960, LightGBM 0.952 to 0.958 |
| H1 predictors, h = 25 | **not supported** (EWMA+slope no, Holt yes, LightGBM no) | lag-adjusted F1 PQ - FQ holds for all three: +0.277 to +0.314 [+0.246, +0.345]. In-time share PQ - FQ: EWMA+slope +0.006 to +0.014 [-0.021, +0.052], Holt +0.044 to +0.063 [+0.015, +0.100], LightGBM +0.006 to +0.014 [-0.017, +0.052] |
| H2 prio, h = 10 | **not supported** (no predictor) | lead A - Q, ms: EWMA+slope +0.1 to +0.2 [-0.4, +0.8], Holt +2.9 to +3.5 [+1.9, +4.6], LightGBM -0.9 to -0.5 [-1.5, +0.2]. Precision A - Q (hypothesised < 0): +0.043 to +0.051 [+0.021, +0.076], -0.001 to +0.011 [-0.023, +0.035], +0.035 to +0.051 [+0.018, +0.069] |
| H2 prio, h = 25 | **not supported** (no predictor) | lead: +4.9 to +5.3 [+3.9, +6.7], +0.5 [-0.9, +1.9], -1.0 [-2.3, +0.3]. Precision: +0.009 to +0.016 [-0.003, +0.028], +0.030 to +0.035 [+0.015, +0.048], +0.020 to +0.023 [+0.004, +0.037] |
| H2 fifo, h = 25 | **not supported** (no predictor) | lead: -2.4 to -2.1 [-2.8, -1.4], -2.6 to -2.5 [-4.0, -0.9], -1.4 to -1.0 [-2.4, +0.1]. Precision (holds for all three): -0.079 [-0.094, -0.059], -0.056 to -0.053 [-0.073, -0.033], -0.070 to -0.069 [-0.088, -0.048] |
| H3 prio, h = 10 | **not supported** | +0.003 to +0.009 [-0.012, +0.024] |
| H3 prio, h = 25 | **not supported** | +0.007 to +0.009 [-0.003, +0.019] |
| H3 fifo, h = 25 | **not supported** | -0.024 to -0.019 [-0.029, -0.012] |
| H4, h = 25 | **supported** (all three predictors) | EWMA+slope +0.104 to +0.106 [+0.082, +0.126], Holt +0.075 to +0.077 [+0.052, +0.096], LightGBM +0.101 [+0.078, +0.122] |

Where three entries are listed they are EWMA+slope, Holt, LightGBM. H3's
better baselines are the frozen ones: Holt in FQ and FA at h = 25 and in PQ at
h = 10, EWMA+slope in PA at h = 10 and in PQ and PA at h = 25.

Ceiling (bursts for which some probe sent in the window was in hand before
the onset; lower / upper offset bound):

| | h = 5 | h = 10 | h = 25 |
|---|---|---|---|
| fifo, of 318 | 0 / 0 | 1 / 1 | 312 / 313 |
| fifo, onsets shifted | 0 / 0 | 2 / 0 | 312 / 312 |
| prio, of 313 | 306 / 308 | 308 / 308 | 310 / 310 |

The paired difference prio - fifo is +0.977 to +0.984 at h = 5 and +0.007 to
+0.010 [-0.012, +0.035] at h = 25. The onset shift per seed is +0.9 to
+3.5 ms (median +2.0).

Stall report on the test seeds: fifo 2775 ms (0.308% of the recorded time,
233 stalls, longest 68.3 ms), prio 569 ms (0.063%, 76 stalls, longest
26.2 ms). Per seed, fifo - prio is +220.6 ms [-38.7, +571.0]: the interval
includes 0, so by the registered rule no transport has clearly more stall
time and nothing is attached to H1. 2752 of fifo's 2775 ms are in two runs,
seeds 101 (1706 ms) and 119 (1046 ms).

Not pre-registered. These analyses and readings were made after the test
result was seen, or have no registered rule. They are exploratory, they change
no verdict, and the report marks them so:

- The check without seeds 101 and 119 (the two fifo runs above): the
  comparisons across transports again on the other eight seeds
  (`analysis/m4/report_m4.py`, `data/m4-report.json`). No comparison changes
  its support: lag-adjusted F1 PQ - FQ at h = 25 is +0.254 to +0.293
  [+0.233, +0.312], H4 +0.090 to +0.123 [+0.079, +0.131], the ceiling
  difference at h = 10 +0.976 to +0.984.
- Linking the stall time of single runs to results: FQ's LightGBM at h = 25
  has its lowest in-time share (0.83, 0.90) and lag-adjusted F1 (0.45, 0.44)
  in seeds 101 and 119. The registered stall report has a rule only for the
  per-seed difference between the transports.
- Reading why H1 with predictors fails at h = 25: the in-time share is 0.92
  to 0.99 in both transports, so it has no room to differ, and the fifo
  penalty shows as precision (0.33 to 0.36 in FQ against 0.68 to 0.72 in PQ).
  The same was seen on the training seeds before the test (cross-validated
  in-time share at h = 25: 0.93 to 0.99 in FQ, 0.97 to 0.99 in PQ,
  `data/m4-cv.json`, committed in dd28113 before the test). The remark was
  made to the user at that point; no note recorded it here, and the verdict
  rule was left as it was.
- Reading a comparison that fails with its interval wholly on the other side
  as an effect in the opposite direction (H2: the arrival side is more
  precise in prio and warns later in fifo; H3 in fifo). The registered rule
  only says "not supported".
- Any explanation of why H2 or H3 failed. None has been tested.
- The two parts of H4 taken apart on the pooled numbers (arrival minus queue
  lag-adjusted F1 at h = 25: -0.096 to -0.058 in fifo, +0.008 to +0.020 in
  prio), and the size of the ablation gap (rate alone against the full
  arrival-side LightGBM: 0.586 against 0.778 at h = 10 and 0.710 against
  0.843 at h = 25 in prio, lower bound). The ablation is registered as a
  reported number without a verdict rule, and its h = 25 part was added in
  the amendment before the test.
- Comparing the test numbers with the cross-validation ("the thresholds
  transferred").

## Milestone 5 (2026-11-16): pointer

Milestone 5 is pre-registered in `data/m5-prereg.md`, not in this file. It
tests on fresh seeds what two analyses made after the Milestone 4 test
suggested. Those analyses were not pre-registered and change no verdict above:

- `analysis/m4/explore_inhand.py` (`data/m4-explore.txt`, commit `621a985`):
  the age of the newest reading in hand at each onset, and the scorer with
  every alarm placed at the time its report is in hand.
- `analysis/ml/deadline_check.py` (`data/m3-deadline.txt`, commit `3a16461`):
  Milestone 3's in-time shares with the deadline at the onset probe's egress.

Thresholds and models for Milestone 5 are frozen in `data/m5-thresholds.json`
and `data/m5-models/`.

## Correction to the Milestone 2 stall rule (2026-11-17, at the user's request)

Step 4's rule flags the probe that ends an arrival gap and the missing probes
inside the gap. A halted switch drops the probes sent while it is halted, but
they are missing behind the probes it had already queued, not inside the gap
(ds040: a 675 ms gap, 46 queued probes, then 331 missing ones). The rule now
also flags the first run of missing probes that starts within 64 samples (the
queue's depth) after the probe ending the gap, up to as many probes as were
sent during the gap (`analyze.flag_stalls(..., after_gap=64)`,
`--stall-after`).

- Recomputed: `report/run_quality.tex` (and `data/m2-runs.csv`),
  `data/m2-train.hsweep.*`, `data/m2-test.hsweep.*`. Only stall fields
  change; before and after are in `data/m2-stall-correction.txt`.
- Not changed: every other Milestone 2 number, and Milestone 3, whose stall
  flag and stall-free subsets keep the first rule (`analysis/ml` loads runs
  without the option).
- The window (64 samples) and the cap were chosen now, with the data in
  view. With the wording "immediately following the gap" taken literally (a
  missing probe directly after the probe ending the gap), ds040's 331 probes
  would stay unflagged, because 46 received probes come first.

## Milestone 5: the egress variant of the program and the `arr_since` field (2026-11-17)

Confirmed by the user after the Step 2 feasibility check; the rules are in
`data/m5-prereg.md` (amendment of 2026-11-17).

- Two programs. `p4/int_burst.p4` is the Milestone 4 program and is not
  edited. The variant is that file with `p4/arr_at_egress.patch` applied
  (`make p4-egress`, `make run-egress`): the `arr_cnt` register is declared at
  the top level, keeps its control-plane name `MyIngress.arr_cnt`, and is read
  once more in `add_hop`, at the probe's egress.
- Hop record v2, offset 22, 2 bytes: `spare` (0) in the Milestone 4 program;
  `arr_since` in the variant: non-probe packets that entered ingress toward
  the probe's egress port between the probe's ingress reading (`arr_cnt`) and
  its egress, saturating at 65535. The record stays 32 bytes. The counter at
  egress is `arr_cnt + arr_since`.
- Collector CSV: one more column at the end, `arr_since` (empty for v1 hops).
  The XDP sink and the collector copy the field whatever the program, so a
  run of the Milestone 4 program has 0 in it. `analysis/m4/hops.py` keeps the
  column when a file has it.
- Analysis: `analysis/m4/cells.py`, side `egress` (signals `Ve`, `rate_e`),
  from the counter read (`arr_since` present) or interpolated from the
  readings at ingress (older recordings).
