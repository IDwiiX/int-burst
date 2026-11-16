# Milestone 5 pre-registration: the in-hand clock on fresh seeds

Written 2026-11-16, before any fresh seed is recorded. Nothing in this file
may change after the first fresh run exists, except by a dated amendment at
the end that says what changed and why.

**Revised 2026-11-16, before any fresh run, after the user's review of the
first version (commit `33387c3`).** What changed:

1. Fresh seeds: 20 instead of 10 (201 to 220), reserves 221 to 230 instead of
   211 to 215. The seed lists in `data/m5-thresholds.json` and
   `analysis/m5/freeze.py` follow (commit `ec0b7b0`); thresholds, folds and
   model files are untouched.
2. Intervals: a prediction must hold on both a percentile-bootstrap and a
   t-based 95% interval; both are reported.
3. P5: what its amendment must contain (a check on seed 200 of the
   interpolated egress counter, with a pass rule fixed beforehand, and what
   happens if it fails).
4. The note under the equivalence margin on what 10 seeds can resolve is
   restated for 20 seeds.

Everything else was approved as written.

## What is being confirmed, and what was already seen

Milestone 4's registered scorer counts a warning's horizon from its probe's
send time. After the test evaluation, an exploratory analysis
(`analysis/m4/explore_inhand.py`, results in `data/m4-explore.txt`, commit
`621a985`) placed every alarm at the time its report is in hand. On the 10
Milestone 4 test seeds it gave, for LightGBM fitted on the in-hand target, at
the lower clock-offset bound (mean [95% interval] of per-seed differences of
F1):

| | h = 10 | h = 25 |
|---|---|---|
| PQ − FQ | −0.002 [−0.022, +0.022] | +0.008 [−0.015, +0.030] |
| FA − FQ | −0.237 [−0.273, −0.198] | −0.213 [−0.240, −0.189] |
| PA − PQ | +0.039 [+0.019, +0.057] | +0.013 [−0.000, +0.027] |

and a median information age of 4.1 ms (FQ) against 24.9 ms (FA).

The scorer, the predictions P1 to P5 and the margin below were all chosen
after seeing these numbers. They were obtained on seeds that had already been
used once for the registered Milestone 4 test. This milestone tests them on
seeds that no analysis has seen.

## Fresh data

- Seeds 201 to 220, each recorded in both transports (fifo, prio): 40 runs of
  90 s. (The Milestone 4 test set was 10 seeds in both transports.)
- Seeds used before in this repository: 1 to 40 (Milestones 2 and 3), 100
  (Milestone 4 calibration), 101 to 130 (Milestone 4 campaign).
  `analysis/m5/freeze.py` refuses to run if a fresh or reserve seed appears
  in any `.run` file under `data/`.
- Same traffic and testbed as the Milestone 4 campaign: probes 500 pkt/s; s1's
  port 750 pkt/s, depth 64; in prio the data queue 250 pkt/s and the probe
  queue without a rate limit; 3 background flows, 90 to 300 pkt/s each,
  log-normal on-times (median 0.1 s, sigma 1.0, 0.01 to 2.0 s), mean off-time
  0.5 s; the same CPU pinning. The two runs of a seed are recorded back to
  back; odd seeds record fifo first, even seeds prio first.
- Recorded with the procedure of `scripts/m4_campaign.sh`; the only change is
  the file prefix (`data/m5-fifo-<seed>.*`, `data/m5-prio-<seed>.*`).
- Data-plane program: the one of the Milestone 4 campaign, unless Step 2 (the
  FA-egress check) is confirmed. In that case the change is written here as a
  dated amendment before the campaign, all fresh runs are recorded with the
  changed program, and Milestone 4's Phase 1 tests and Phase 3 calibration
  checks are repeated first on seed 200, which is never scored.
- Exclusion, decided from the `.run` and `.check` files before anything is
  scored:
  1. Milestone 4's rule: `check_csv` must pass (probe loss at most 10% in
     total and 1% with the queue not full; in prio no probe dropped at the
     priority queue). If either run of a seed fails, the seed is excluded in
     both transports.
  2. New here: a seed is also excluded if either of its runs has a lasting
     step of s1's clock against the collector's
     (`analysis/ml/deadline_check.clock_step`: the fastest report after some
     probe takes more than 5 ms longer or shorter than the fastest one before
     it, with at least 1000 probes on each side). The scorer assumes one
     offset per run. No kept Milestone 4 run has such a step; one Milestone 2 run
     (ds040) has.
- An excluded seed is replaced by the next unused reserve seed, 221 to 230 in
  this order, recorded in both transports under the same rules, until 20
  seeds are kept or the reserve is used up. Fewer than 5 kept seeds: no
  prediction is judged.

## Ground truth and clocks

As in Milestone 4 (`SPEC.md`, "Ground truth", "Clocks and scoring";
`analysis/m4/truth.py`, `analysis/m4/cells.py`):

- Backlog W(t) of the queue that holds data, on s1's clock, on a 2 ms grid.
  fifo: the probes' own `deq_qdepth` at their `egress_ts`. prio:
  `last_data_qdepth` at `last_data_ts`. A burst is W >= 20 for at least
  10 ms; gaps under 100 ms are merged. The onset is the burst's first grid
  point.
- Switch time is moved to the collector's clock with one offset per run,
  known between two bounds: lower = max(send time − ingress time), upper =
  min(collector receive time − egress time).

## Scorer: the in-hand clock

Exactly the scorer of the Milestone 4 exploration:
`explore_inhand.on_hand_clock(run)` followed by `cells.score`.

- An alarm is placed at T, the collector receive time of the probe that
  raised it.
- Alarms with T inside a burst (onset <= T < end) are dropped.
- An alarm is a true positive if the next onset after T is at most h × 2 ms
  later.
- A burst is predicted if an alarm has T in [onset − h × 2 ms, onset).
- Per seed and cell: precision = true-positive alarms / alarms; recall =
  predicted bursts / bursts; F1 from the two (0 if the seed has bursts and no
  alarm). A seed without a burst in a cell has no F1 there and drops out of
  the differences that use it.

Primary: the lower offset bound. Horizons: h = 10 (20 ms) and h = 25 (50 ms).

## Cells and predictors

Cells as in Milestone 4: FQ (fifo, queue-side), FA (fifo, arrival-side), PQ
(prio, queue-side), PA (prio, arrival-side); signals and features as in
`analysis/m4/cells.py`.

- Primary predictor: LightGBM "retargeted", fitted on the in-hand target (an
  onset within h × 2 ms after the report is in hand; rows in hand outside
  bursts, lower bound), with Milestone 3's frozen settings per h.
- Secondary predictors: EWMA+slope (weight 0.2) and Holt (Milestone 4's
  parameters).

## Thresholds and models (frozen)

`data/m5-thresholds.json` and `data/m5-models/`, produced by
`analysis/m5/freeze.py` (commit `0711973`) and committed with the first version
of this file.

- Chosen on all 27 kept seeds of the Milestone 4 campaign per transport: its
  17 training seeds and its 10 test seeds. Seeds 102, 109 and 123 stay
  excluded.
- EWMA+slope and Holt: the level from 1 to 64 with the best pooled F1 under
  the scorer above, lower bound, on the 27 seeds.
- LightGBM: out-of-fold scores from GroupKFold by seed (5 folds over the 27
  seeds); the threshold is the candidate with the best pooled F1 of those
  scores on the 27 seeds. The model applied to the fresh seeds is fitted on
  all 27 seeds and stored as a file; its SHA-256 is in the JSON. It is loaded
  from that file, not fitted again.
- The folds' own picks and the out-of-fold F1 are in the JSON for
  information.

The frozen values (the JSON is the reference; F1 here is on the 27 existing seeds, each
seed scored with the threshold picked without its fold):

| Cell | h | Predictor | Frozen threshold | Out-of-fold F1, lower bound | Upper bound |
|---|---|---|---|---|---|
| FQ | 10 | LightGBM (primary) | 0.995477 | 0.857 | 0.868 |
| FQ | 10 | EWMA+slope | 21 | 0.865 | 0.887 |
| FQ | 10 | Holt | 22 | 0.807 | 0.820 |
| FQ | 25 | LightGBM (primary) | 0.992909 | 0.884 | 0.895 |
| FQ | 25 | EWMA+slope | 27 | 0.832 | 0.851 |
| FQ | 25 | Holt | 26 | 0.800 | 0.814 |
| FA | 10 | LightGBM (primary) | 0.979662 | 0.642 | 0.649 |
| FA | 10 | EWMA+slope | 16 | 0.398 | 0.428 |
| FA | 10 | Holt | 18 | 0.471 | 0.505 |
| FA | 25 | LightGBM (primary) | 0.977185 | 0.686 | 0.695 |
| FA | 25 | EWMA+slope | 21 | 0.629 | 0.655 |
| FA | 25 | Holt | 21 | 0.641 | 0.662 |
| PQ | 10 | LightGBM (primary) | 0.995230 | 0.851 | 0.858 |
| PQ | 10 | EWMA+slope | 20 | 0.869 | 0.885 |
| PQ | 10 | Holt | 21 | 0.846 | 0.859 |
| PQ | 25 | LightGBM (primary) | 0.991367 | 0.871 | 0.879 |
| PQ | 25 | EWMA+slope | 23 | 0.869 | 0.875 |
| PQ | 25 | Holt | 25 | 0.841 | 0.849 |
| PA | 10 | LightGBM (primary) | 0.995107 | 0.897 | 0.904 |
| PA | 10 | EWMA+slope | 21 | 0.907 | 0.920 |
| PA | 10 | Holt | 21 | 0.869 | 0.869 |
| PA | 25 | LightGBM (primary) | 0.991847 | 0.910 | 0.918 |
| PA | 25 | EWMA+slope | 26 | 0.877 | 0.887 |
| PA | 25 | Holt | 26 | 0.852 | 0.863 |

## Equivalence margin

±0.05 F1. Justification: it is one sixth of the PQ − FQ gap of +0.28 to +0.31
that the registered Milestone 4 scorer attributed to the lane, and about twice
the half-width (0.02 to 0.03) of the per-seed 95% interval that 10 seeds gave
in the exploration, so a gap of the old size cannot pass and a difference
inside the margin can be resolved.

Consequence to be aware of: if the seed-to-seed spread is what the exploration
showed, 20 seeds give an interval half-width of about 0.015 to 0.02, so an
equivalence prediction can only pass if the true difference is within about
±0.03. (With the 10 seeds of the first version: about ±0.02.)

## Predictions

Each is judged on per-seed paired differences over the n kept fresh seeds,
with two 95% intervals for their mean:

- percentile bootstrap: 10,000 resamples of the seeds, generator seed 0, as
  `evaluate_m4.paired_ci`;
- t-based: mean ± t(n − 1) × SD / √n, with the 97.5% point of Student's t
  and the sample standard deviation (n − 1 in the denominator) of the per-seed
  differences.

A prediction holds only if BOTH intervals satisfy it; both are reported.
Primary predictor, lower offset bound. Cell names stand for the per-seed F1
of the cell. "The interval" below means each of the two.

- **P1** PQ − FQ: the interval lies entirely within [−0.05, +0.05].
- **P2** FA − FQ: the interval lies entirely below 0.
- **P3** (FQ − FA) − (PA − PQ): the interval lies entirely above 0.
- **P4** Median information age: per seed, the median over the fifo run's
  bursts of the age of FA's reading minus the same for FQ's reading; the
  interval lies entirely above 10 ms. Age as in
  `explore_inhand.info_age`: for each burst, take the newest probe in hand
  before the onset; age = onset − the time its reading was taken (FQ: the
  probe's egress; FA: the probe's ingress).
- **P5** (pending Step 2; only if FA-egress is feasible and confirmed)
  FA-egress − FQ: the interval lies entirely within [−0.05, +0.05]. FA-egress
  is the arrival-side cell in fifo with the arrival counter read at the
  probe's egress.

P1, P2, P3 and P5 are judged at h = 10 and at h = 25. A prediction is PASS
only if it holds at both horizons; otherwise it is FAIL, and the result at
each horizon is reported. P4 has no horizon. For P1 and P5 a FAIL is reported
as either "outside the margin" (both intervals lie entirely outside) or "not
resolved" (anything else).

## Secondary analyses (reported, they decide nothing)

- The same differences at the upper offset bound.
- The strict deadline: each onset is moved back to the time of the last
  backlog reading below 20 before it (fifo: the egress of the previous probe;
  prio: the previous `last_data_ts`), since the queue reached 20 somewhere
  between the two readings. Alarms in hand from that time on are dropped.
- EWMA+slope and Holt in place of LightGBM.
- F1 counting only warnings with a lead of at least one nominal probe gap
  (2 ms), and of at least 5 ms: an alarm is a true positive, and a burst is
  predicted, only if onset − T is at least that lead.
- PA − PQ and PA − FA; precision, recall, median lead and alarm episodes per
  minute per cell; the information age of all cells.
- The stall report of Milestone 4 (`analysis/m4/stalls.py`) per transport.

## Not fixed yet, to be fixed by amendment before any fresh run

- FA-egress (P5), if Step 2 finds it feasible and the user confirms it. The
  amendment must contain:
  - the change to the P4 program;
  - that cell's thresholds and model. First choice: build the FA-egress
    signal on the 27 existing seeds by interpolating their arrival counter at
    each probe's egress time, and freeze thresholds and model on that as
    above;
  - a check on seed 200, recorded with the changed program, comparing the
    interpolated egress counter with the counter the changed program really
    reads, with a pass rule fixed in the amendment before seed 200 is
    recorded;
  - if that check fails: FA-egress is fitted instead on newly recorded
    training seeds with the changed program (their seeds, never used before
    and outside 201 to 230, are listed in the amendment).
  P5 is judged on the counter the changed program really reads on the fresh
  seeds.
- The scoring script for Step 3, with its tests: committed before the first
  fresh run is recorded, and its commit written here.

## If something frozen has to change

Stop and tell the user before changing it.
