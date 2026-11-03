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
