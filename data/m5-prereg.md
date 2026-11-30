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

---

# Amendment 1 (2026-11-17): two campaigns, FA-egress, the scoring script

Written before seed 200 or any fresh run is recorded; no run of Milestone 5
exists. Decided by the user after the Step 2 feasibility check. Where this
amendment and the text above differ, the amendment applies. Everything it
does not mention stays as written above.

## 1. Two campaigns instead of one

The text above ("Fresh data") said that, if FA-egress was confirmed, all fresh
runs would be recorded with the changed program. Changed: P1 to P4 are tested
on the unchanged Milestone 4 program, so that the change cannot affect them.

**Campaign A (P1, P2, P3, P4).** Seeds 201 to 220, reserves 221 to 230,
exactly as pre-registered above. Data-plane program: `p4/int_burst.p4`, the
file the Milestone 4 campaign was recorded with (unchanged since commit
`0cffba9`; SHA-256 `7953b2b7…b7514`, checked by `tests/test_p4_variant.py`).
Testbed started with `make run`; recorded with
`sudo CAMPAIGN=m5 scripts/m4_campaign.sh 201 220` as `data/m5-<mode>-<seed>.*`.

**Campaign B (P5).** The changed program (section 2). Testbed started with
`make run-egress`. Seed 200 is its calibration seed and is never scored
(section 4). Then seeds 231 to 250, reserves 251 to 260, recorded with
`sudo CAMPAIGN=m5b scripts/m4_campaign.sh 231 250` as
`data/m5b-<mode>-<seed>.*`: same traffic, same testbed settings, both
transports per seed in the same order rule, the same two exclusion rules and
the same replacement rule as Campaign A (an excluded seed is replaced by the
next reserve seed, 251 to 260 in this order; fewer than 5 kept seeds: P5 is
not judged).

- P5 is judged on Campaign B only: FA-egress − FQ, paired within the fifo
  run of each kept seed, primary predictor, lower bound, both horizons, both
  intervals, margin ±0.05, as P5 is worded above.
- FQ, FA, PQ and PA from Campaign B, and every contrast among them, are
  reported as secondary. P1 to P4 are judged on Campaign A only.
- Seeds 200 and 231 to 280 were never used (`analysis/m5/freeze_egress.py`
  checks them against every `.run` file under `data/`, as `freeze.py` does for
  201 to 230).

One thing is common to both campaigns and differs from Milestone 4: the XDP
sink and the collector (commit `6220134`). They copy one more 16-bit field of
each hop record into the CSV (column `arr_since`, the last one). Campaign A's
program writes 0 there, as the Milestone 4 program always did. The program,
the senders, the queues and the recording procedure of Campaign A are those
of Milestone 4.

Which program recorded a run is checked from the data before anything is
scored (`score.program_check`): a Campaign A run must have `arr_since` = 0 in
every probe; a Campaign B fifo run must have it non-zero somewhere. If a run
fails this, nothing is scored and the user is told.

## 2. The change to the P4 program

`p4/arr_at_egress.patch` (commit `b86d5ab`), applied to `p4/int_burst.p4` at
build time (`make p4-egress`); the Milestone 4 source is not edited.

- The `arr_cnt` register (non-probe packets that entered ingress toward each
  egress port) is declared at the top level instead of inside the ingress
  control, so that the egress control can read it. It keeps its control-plane
  name, `MyIngress.arr_cnt`, so the control scripts are unchanged.
- In `add_hop` (egress), the register is read once more for the probe's
  egress port, and the difference to the value the probe read at ingress is
  written into the 16 spare bits of the hop record (`arr_since`, saturating at
  65535). The record stays 32 bytes; nothing else in it changes.
- The counter at the probe's egress is therefore `arr_cnt + arr_since`.

`tests/test_p4_variant.py` checks that the two compiled programs differ only
in this: the same registers under the same names, the same tables, actions
and parser, one added `register_read` of `arr_cnt` in `MyEgress.add_hop`, and
`spare` renamed in the hop header. `tests/p4_offline.py` and
`tests/p4_timed.py` run on the variant with `P4_PROGRAM=int_burst_egress`.

## 3. The FA-egress cell, its thresholds and its models (frozen)

Signal (`analysis/m4/cells.py`, side `egress`, commit `9ac49f5`): the counter
at each received probe's egress, c, and the probe's egress time, e. The
virtual backlog `Ve` and the rate `rate_e` are built from consecutive received
probes' (e, c) exactly as FA's `V` and `rate` are built from the ingress time
and the ingress reading (drain 250 pkt/s, clipped to 0..64). Features: the
same columns as FA, on `Ve` and `rate_e`. Predictors, horizons, scorer,
LightGBM and Holt settings: those of the other cells.

On the fresh seeds of Campaign B, c is the counter the changed program reads.
No existing recording carries it. For the freeze, c is therefore interpolated
on the 27 existing fifo runs: the readings (ingress time, `arr_cnt`) of all
received probes of the run, interpolated linearly at the probe's egress time
and rounded to the nearest integer; after the last reading its value is held
(`cells.egress_counter`). This uses the readings of later probes that entered
s1 before this probe left it, which is the information the changed program
puts into the probe itself.

Frozen with `analysis/m5/freeze_egress.py` (commit `b40141e`) into
`data/m5-thresholds-egress.json` (SHA-256 `f66fcdb1…5d35ce`) and
`data/m5-models/FAe_h10.txt`, `FAe_h25.txt`, committed with this amendment.
Same 27 seeds, same 5 folds, same way of choosing thresholds as above;
`data/m5-thresholds.json` and the eight earlier model files are only read and
are unchanged (SHA-256 of the JSON still `15c1af1b…f965cb`).

| Cell | h | Predictor | Frozen threshold | Out-of-fold F1, lower bound | Upper bound |
|---|---|---|---|---|---|
| FA-egress | 10 | LightGBM (primary) | 0.995383 | 0.894 | 0.899 |
| FA-egress | 10 | EWMA+slope | 21 | 0.892 | 0.903 |
| FA-egress | 10 | Holt | 22 | 0.834 | 0.836 |
| FA-egress | 25 | LightGBM (primary) | 0.994185 | 0.908 | 0.920 |
| FA-egress | 25 | EWMA+slope | 26 | 0.852 | 0.863 |
| FA-egress | 25 | Holt | 27 | 0.812 | 0.822 |

Model files, SHA-256: `FAe_h10.txt` `29f6b71d1d36ef405b4ce54c082cca656dabf763b0d3be1b0702ea742d86024f`;
`FAe_h25.txt` `2ffc4f84c9dd8d9398e9b037e1e106bdf6448093851f85deb4fa458224ff939b`.

## 4. Seed 200

Recorded first, with the changed program, in both transports
(`sudo CAMPAIGN=m5b scripts/m4_campaign.sh 200 200`). Never scored.

Before it is recorded, the offline data-plane and collector tests must pass
on the variant: `tests/test_p4_variant.py`, `tests/p4_offline.py` and
`tests/p4_timed.py` with `P4_PROGRAM=int_burst_egress`, `tests/test_parser.py`.
(The text above called these "Milestone 4's Phase 1 tests"; in `SPEC.md` they
are Phase 2.)

On the two runs of seed 200:

1. **Calibration checks of Milestone 4's Phase 3**, unchanged:
   `analysis/m4/calibrate.py data/m5b-fifo-200 data/m5b-prio-200
   --out data/m5b-calibration` (mode, probe lane, arrivals, burst count,
   onsets, recording). All are reported. If one fails, Campaign B is not
   recorded and the user is told.
2. **The egress-counter check** (`analysis/m5/score.py --seed200`, output
   `data/m5b-seed200.json`): for every received probe of the fifo run, the
   interpolated counter of section 3 against the counter the program read,
   `arr_cnt + arr_since`. **Pass rule, fixed now:** the two are within 1
   packet for at least 95% of the received probes AND within 2 packets for at
   least 99%. The same numbers for the prio run are reported and decide
   nothing (a probe in the lane does not wait).

If the egress-counter check passes, Campaign B is scored with the frozen
values of section 3.

**If it fails:** training seeds 261 to 280 are recorded with the changed
program (`sudo CAMPAIGN=m5b scripts/m4_campaign.sh 261 280`, both transports
as always). A training seed is used if both of its runs pass the two
exclusion rules; there is no replacement; with fewer than 10 usable training
seeds, stop and ask the user. FA-egress is then frozen on the fifo runs of
the usable training seeds, with the counter as read, by
`analysis/m5/freeze_egress.py --recorded` (5 folds by seed over them, the
same settings, scorer and way of choosing thresholds), into
`data/m5-thresholds-egress-recorded.json` and `data/m5-models/FAe_rec_h*.txt`,
which are committed before Campaign B is recorded. Campaign B is then scored
with those. The other four cells keep their frozen values in either case.

## 5. The scoring script

`analysis/m5/score.py` with `tests/test_m5_score.py`, commit `89e7a57`
(the FA-egress freeze and the signal it reads: `b40141e`, `9ac49f5`; the file
reader for the new column: `6220134`). It fits and chooses nothing. It
refuses to score if a frozen file is modified or not committed or a model
file does not have its recorded SHA-256, if a fresh seed or a needed reserve
seed is not recorded, if a reserve seed was recorded without being needed, or
if a run was recorded by the wrong program.

- `--campaign A` → `data/m5-result.json`, `.txt`: P1 to P4.
- `--seed200` → `data/m5b-seed200.json`, `.txt`: the check of section 4.
- `--campaign B` → `data/m5b-result.json`, `.txt`: P5, and the other
  contrasts as secondary.
- `--rehearsal` → `build/m5/rehearsal.*`: the 27 existing seeds through the
  same code. It tests the script, not the predictions (section 7).

## 6. Points the text above left open, fixed now

None of these was chosen with fresh data in view; none exists.

- "Lies entirely within [−0.05, +0.05]" includes the end points. "Entirely
  below 0", "above 0" and "above 10 ms" are strict.
- P4, per seed: the median, over the fifo run's bursts that have a probe in
  hand before the onset, of the age of FA's reading, minus the same median
  for FQ's reading (a difference of two medians), at the lower offset bound.
  The upper bound is reported.
- A contrast is computed over the kept seeds that have an F1 in every cell
  it uses. With fewer than 2 such seeds there is no t-based interval and the
  prediction cannot hold. The rule "fewer than 5 kept seeds: no prediction is
  judged" is applied to the kept seeds of the campaign.
- Strict deadline: an onset with no backlog reading below 20 before it stays
  where it is.
- Required lead (2 ms, 5 ms): a burst counts as predicted by its first alarm
  in the window, so it needs that alarm to have the lead.
- Each secondary analysis changes one thing against the primary one (upper
  bound; strict deadline; EWMA+slope; Holt; lead of at least 2 ms; of at
  least 5 ms) and reports every contrast at both horizons with both
  intervals.
- The clock-step rule is evaluated on s1's hop rows of each run, with the
  limits stated above.

## 7. What was seen before this amendment

So that P5 is read for what it is:

- The out-of-fold F1 of FA-egress on the 27 existing seeds (table in section
  3): 0.894 and 0.908 for LightGBM at h = 10 and 25, against 0.857 and 0.884
  for FQ. On these seeds, with the interpolated counter, FA-egress is not
  below FQ but above it.
- The rehearsal of the scoring script on the same 27 seeds
  (`build/m5/rehearsal.txt`; thresholds chosen on these seeds, LightGBM
  scored on the seeds it was fitted on, so none of it is a test). It
  reproduces the freeze's pooled F1 for EWMA+slope and Holt in every cell,
  horizon and bound. Its FA-egress − FQ, primary setting: +0.036
  [+0.025, +0.046] (bootstrap), [+0.025, +0.047] (t) at h = 10; +0.042
  [+0.032, +0.051], [+0.031, +0.052] at h = 25. With these numbers P5 would
  not hold at h = 25 (not resolved: the interval crosses +0.05). Its PQ − FQ:
  −0.003 [−0.013, +0.007] and +0.020 [+0.007, +0.033]; FA − FQ: −0.145 and
  −0.143; (FQ − FA) − (PA − PQ): +0.107 and +0.139; median-age difference
  +21.1 ms.
- P5 is kept as the user worded it: equivalence within ±0.05. Whether to
  restate it (for example as "not worse than FQ by more than 0.05") is the
  user's decision and would have to be made, and written here, before seed
  200 is recorded.
- Feasibility test of Step 2 (not on recorded data): four existing fifo runs,
  the counter at every second probe rebuilt from the other half (a 4 ms gap):
  within 1 packet for 97.5% of the probes, never above 2. The pass rule of
  section 4 was proposed with this in view.

---

# Amendment 2 (2026-11-30): P5 as non-inferiority, recording order, versions

Written before seed 200 or any fresh run is recorded; no run of Milestone 5
exists. Decided by the user; it is the decision on P5's wording that
Amendment 1 (section 7) left open. Where this amendment and the text above,
Amendment 1 included, differ, this amendment applies. Everything it does not
mention stays as written above.

## 1. P5 (primary): non-inferiority instead of equivalence

**P5** FA-egress − FQ: the lower end of the interval lies above −0.05
(FA-egress is not worse than FQ by more than 0.05).

- Contrast, data and predictor as in Amendment 1, section 1: the per-seed F1
  of the in-hand scorer (the F1 of every prediction above; `lag_f1` in
  `analysis/m4/cells.py`), paired within the fifo run of each kept seed of
  Campaign B, LightGBM, both 95% intervals.
- Judged at h = 10 and h = 25 and at both offset bounds, lower and upper.
  PASS only if it holds in all four combinations; otherwise FAIL, and the
  result in each is reported. (P1 to P4 stay judged at the lower bound only.)
- "Above" is strict, as in Amendment 1, section 6.
- A FAIL is "outside the margin" if both intervals lie entirely below −0.05,
  otherwise "not resolved".
- Fewer than 5 kept seeds in Campaign B: P5 is not judged.

Why: the ±0.05 equivalence wording would count FA-egress doing better than FQ
as a failure, which is not what P5 tests. The change removes the upper
limit. It also adds one requirement: P5 must hold at the upper offset bound
as well.

## 2. P5b (secondary)

**P5b** FA-egress − FQ: the lower end of the interval lies above 0
(FA-egress is better than FQ).

Same contrast, data and judging as P5 (both intervals, both horizons, both
bounds, strict). It was suggested by the in-sample rehearsal on the 27
Milestone 4 seeds (section 7) and is tested only on Campaign B's fresh seeds.
Its verdict is reported next to P5's; P5 is the primary prediction.

## 3. FA-egress − FA-ingress (secondary, no verdict)

Campaign B's program records both counters in every probe: `arr_cnt`, read at
ingress, and `arr_since` (Amendment 1, section 2). On Campaign B's fifo runs,
FA (the counter read at ingress) and FA-egress (the counter at egress) are
therefore computed on the same runs. FA-egress − FA is reported, paired by
seed, at both horizons, both bounds and with both intervals, for the primary
predictor and in each secondary setting. No verdict.

## 4. The tolerance of `tests/p4_timed.py`

Commit `1660f62` (2026-11-17, after Amendment 1 was committed in `02bc3f0`,
before any run of Milestone 5) loosened two checks of the timed BMv2 test, one
of the tests the variant must pass before seed 200 is recorded (Amendment 1,
section 4):

- The data rate measured from the counter at egress: within 10% of the
  550 pkt/s sent, instead of 5%. Why: in this harness egress times jitter by
  a few ms, and the rate is measured over 0.12 s.
- The interpolated counter against the counter read: within 1 + 550 pkt/s × L
  packets for at least 95% of the probes and within 2 + 550 pkt/s × L for at
  least 99%, instead of 1 and 2 packets. L is the 95th percentile, over the
  test run's probes, of the part of a probe's stay that its queueing does not
  explain (`egress_ts − ingress_ts − qtime`). For example, L = 1 ms widens the
  bounds from 1 and 2 to 1.55 and 2.55 packets. Why: `ingress_ts` is stamped
  when BMv2 receives the packet, but `arr_cnt` is read when the ingress thread
  processes it. In this harness that thread can lag by milliseconds, and the
  interpolated counter then runs ahead of the one read, by the data that
  arrives during the lag.

The seed-200 pass rule (Amendment 1, section 4) is unchanged: within 1 packet
for at least 95% of the fifo run's received probes AND within 2 packets for
at least 99%. If the same lag occurs on the testbed and the check fails, the
fallback of Amendment 1, section 4 applies.

## 5. Software versions in the run records

Every run recorded for Milestone 5 (seed 200, Campaign B, any fallback
training seeds, Campaign A, and the reserves of either campaign) carries four
more lines in its `.run` record, written by `scripts/gen_dataset.sh`: the
kernel (`kernel=`), BMv2 (`bmv2=`), p4c (`p4c=`) and bpftool (`bpftool=`)
versions. Nothing else in the recording changes. With this, Campaign A's
records also differ from Milestone 4's in these four lines, in addition to
the `arr_since` column (Amendment 1, section 1). Milestone 4's runs have no
such lines; `SPEC.md` (Phase 0) gives BMv2 1.15.6-0bf80968 and p4c 1.2.5.17
for that milestone.

## 6. Recording order

1. Seed 200, with the changed program (`make run-egress`;
   `sudo CAMPAIGN=m5b scripts/m4_campaign.sh 200 200`), once the variant tests
   of Amendment 1, section 4 pass. Then its calibration checks and its
   egress-counter check.
2. If both pass: Campaign B, seeds 231 to 250, with any reserve seeds (251 to
   260) that its exclusion rules call for. Then Campaign A (`make run`;
   `sudo CAMPAIGN=m5 scripts/m4_campaign.sh 201 220`), with any reserve seeds
   (221 to 230) that its exclusion rules call for.
3. If the egress-counter check fails: the training seeds 261 to 280 with the
   changed program; the FA-egress freeze on them
   (`analysis/m5/freeze_egress.py --recorded`), committed; Campaign B;
   Campaign A. The rest of Amendment 1, section 4 applies.
4. If a calibration check of seed 200 fails: Campaign B is not recorded and
   the user is told (Amendment 1, section 4). Nothing else, Campaign A
   included, is recorded until the user decides.

## 7. What was seen before this amendment

The rehearsal of Amendment 1, section 7 (`analysis/m5/score.py --rehearsal`,
output `build/m5/rehearsal.txt`): the 27 Milestone 4 seeds the thresholds were
chosen on, with LightGBM scored on the seeds it was fitted on. It tests the
script and is not a test of any prediction.

FA-egress − FQ, LightGBM, mean of the per-seed differences of F1 with the
bootstrap and the t-based 95% intervals:

| Bound | h | Mean | Bootstrap | t-based |
|---|---|---|---|---|
| lower | 10 | +0.036 | [+0.025, +0.046] | [+0.025, +0.047] |
| lower | 25 | +0.042 | [+0.032, +0.051] | [+0.031, +0.052] |
| upper | 10 | +0.028 | [+0.017, +0.038] | [+0.017, +0.038] |
| upper | 25 | +0.038 | [+0.028, +0.047] | [+0.028, +0.049] |

- On these numbers, P5 as worded now would hold in all four combinations, and
  so would P5b.
- In every secondary setting of the rehearsal (strict deadline, EWMA+slope,
  Holt, lead of at least 2 ms and of at least 5 ms) the lower ends of
  FA-egress − FQ were above 0; the smallest was +0.004 (Holt, h = 25,
  t-based).
- The original equivalence result (the rule of Amendment 1, lower bound):
  holds at h = 10; not resolved at h = 25 (both intervals cross +0.05); P5
  FAIL. **Superseded by Amendment 2 before recording.**
- Also in the rehearsal: the pooled F1 of FA and FA-egress (LightGBM, lower
  bound): 0.756 and 0.938 at h = 10, 0.739 and 0.926 at h = 25. The per-seed
  contrast FA-egress − FA (section 3) was not computed.
- The rehearsal's other contrasts are listed in Amendment 1, section 7.

## 8. Code changes, committed before seed 200

- `analysis/m5/score.py` and `tests/test_m5_score.py`: P5's new rule at both
  bounds, P5b, and the FA-egress − FA contrast.
- `scripts/gen_dataset.sh`: the four version lines.

Their commits are written here before seed 200 is recorded.

---

# Amendment 3 (2026-11-30): the failed seed-200 attempt, its cause, the fix, seed 200 again

Written after the first attempt at seed 200 and before any run of Campaign A
or B; no fresh seed (201 to 260) is recorded. Decided by the user. Where this
amendment and the text above differ, this amendment applies. No threshold,
model, scorer, prediction, margin, exclusion rule or replacement rule
changes.

## 1. The failed attempt

- Recorded 2026-11-30 with the changed program (`make run-egress`), at commit
  `56f6fae`: `data/m5b-prio-200.*` (12:57:58 to 12:59:36) then
  `data/m5b-fifo-200.*` (12:59:38 to 13:01:15), both `check_csv` pass.
  Records committed in `e1d2fa6`, check outputs in `eee750e`. They stay in the
  repository and are never scored.
- Calibration (Amendment 1, section 4; `data/m5b-calibration.*`): mode, probe
  lane, arrivals, burst count and recording pass; **onsets fail**: 0 of 34
  onsets matched within 20 ms (limit 85%). As Amendment 1 requires, Campaign
  B was not recorded.
- Egress-counter check (`data/m5b-seed200.*`): passes. fifo: within 1 packet
  for 99.93% of the received probes, within 2 for 100.00%, at most 3; prio
  (decides nothing): 99.72%, 99.81%, at most 8. The check compares two
  readings on s1's own clock, so the cause below does not enter it. It is not
  carried over: seed 200 is checked again (section 4).
- Exclusion rule 2 (a lasting clock step) flags both runs: prio at received
  probe 22916, fifo at received probe 41659 (`deadline_check.clock_step`
  reports one step per run).

## 2. Cause

- **BMv2 stamps packets with the realtime clock.** `simple_switch` takes
  `ingress_global_timestamp`, `egress_global_timestamp`, `enq_timestamp` and
  `deq_timedelta` from `get_ts()`, the time since start on
  `std::chrono::high_resolution_clock` (BMv2 1.15.6-0bf80968,
  `targets/simple_switch/simple_switch.h:78`, `simple_switch.cpp:257-259,
  393-394, 654-663`). In the installed libstdc++ (GCC 13.3),
  `high_resolution_clock` is `system_clock`
  (`/usr/include/c++/13/bits/chrono.h:1289`), whose `now()` calls
  `clock_gettime(CLOCK_REALTIME)` (disassembly of
  `/usr/lib/x86_64-linux-gnu/libstdc++.so.6.0.33`: clock id 0; `steady_clock`
  passes 1, `CLOCK_MONOTONIC`). The collector, the probe sender and the
  background sender use `CLOCK_MONOTONIC`. A step of the realtime clock is
  therefore a lasting step of s1's clock against the collector's.
- **The queues' rate limiter uses the same clock**
  (`include/bm/bm_sim/queueing.h:381, 692`): each packet's send time is
  `max(now, last send + 1/rate)` (`:451-452`) and it leaves once that time has
  passed (`:571-584`). A forward step makes every queued packet due at once.
  This is read from the code; it was not checked in the data.
- **What happened in the runs.** s1's clock moved forward against the
  collector's once in the prio run (+1366.7 ms, 47.9 s after the collector
  started) and twice in the fifo run (+1186.6 ms at 18.0 s, +1182.6 ms at
  86.0 s). Their sums match the offset bounds that `calibrate.py` found
  reversed (prio −1364.8 ms, fifo −2367.3 ms). Each coincides with a
  "Clock change detected" of `systemd-resolved` in the journal, which reports
  a discontinuous change of `CLOCK_REALTIME`: fifo 12:59:58.026 and
  13:01:07.213, against realtime readings of 12:59:58.031 and 13:01:07.215
  just after the steps; prio 12:58:48.865, against 12:58:47.681, the 1.18 s
  difference coming from a further change at 12:57:59.749, after the
  collector started (12:57:58.42) and before the first probe.
- **What steps the clock: `systemd-timesyncd`.** Two time-sync agents run on
  this machine: `systemd-timesyncd` (enabled on WSL by the drop-in
  `/usr/lib/systemd/system/systemd-timesyncd.service.d/wsl.conf`, "so WSL clock
  is synced on resume from suspend of the host"; NTP server ntp.ubuntu.com,
  polling every 32 s, jitter 533.9 ms at 13:07) and the kernel's Hyper-V time
  sync (`hv_utils`, booted with `hv_utils.timesync_implicit=1`). The journal
  does not name the process that changes the clock; the log below ties the
  changes to NTP replies.
- **A 10-minute log** of `CLOCK_REALTIME − CLOCK_MONOTONIC`, once per second,
  13:06:08 to 13:16:19, with nothing recording (kept in `build/m5/clock-logs/`,
  not committed): 9 changes larger than 1 ms, all forward, +1150 to +1887 ms,
  34 to 142 s apart, +12.14 s in total; between them no one-second change
  exceeded 0.024 ms. Each of the 9 has a "Clock change detected" in the
  journal between the two samples that show it. Two coincide to the millisecond with
  `systemd-timesyncd` logging "Contacted time server" (13:08:48.459,
  13:15:42.284), each after a series of unanswered NTP requests. From
  13:06:26 to 13:08:48 the clock did not change at all (142 s, including
  13:07:44 to 13:08:14, when four NTP requests went unanswered), so the
  Hyper-V time sync made no step in those 142 s.
- After the log, the system clock agreed with the RTC (the host's time)
  within 1 s. Between steps the clock of this machine falls behind by about
  2% (12.14 s in 599 s of `CLOCK_MONOTONIC`), and `systemd-timesyncd` steps it
  forward when an NTP reply arrives. Why the clock falls behind was not
  investigated. With the realtime clock left alone, realtime and monotonic
  differ by a constant, which is what the scorer's one offset per run
  assumes.
- **Clock rate.** Between steps, the realtime and the monotonic clock run at
  the same rate, both about 2% slow against the host (the time server, with
  which the host's clock agreed). Every rate and delay in this study is
  therefore in the VM's clock, not in true seconds. Whether that was also
  true in Milestone 4 is not known. This is added to the report's
  limitations (commit `685bcf5`).
- The journal of every boot it still holds (since 2026-11-17) has such
  changes, from 0 to 653 per boot. It does not reach the Milestone 4
  recording (2026-11-16); no kept Milestone 4 run has a clock step.

## 3. The fix

None of this changes a scoring rule; it keeps the clock still while
recording and records whether it was.

1. **Both time syncs paused from the start, before the gate**, and kept
   paused until the last run of Milestone 5: `systemd-timesyncd`
   (`sudo timedatectl set-ntp false`, which stops and disables it) and the
   Hyper-V implicit sync
   (`echo 0 | sudo tee /sys/module/hv_utils/parameters/timesync_implicit`).
   Both are restored after the last run of Milestone 5
   (`sudo timedatectl set-ntp true`;
   `echo 1 | sudo tee /sys/module/hv_utils/parameters/timesync_implicit`).
   Why both: with timesyncd stopped, the clock's loss of about 2% adds up to
   about 80 s over a 65-minute campaign, and nothing shows that the Hyper-V
   sync would not step the clock during a campaign after a 10-minute gate
   has passed.
2. **A clock gate before every campaign** (seed 200, Campaign B, Campaign A,
   any fallback training seeds), run by `scripts/m4_campaign.sh` before its
   first run. `scripts/clock_gate.py gate` refuses at once unless both time
   syncs are paused (`systemd-timesyncd` not active, `timesync_implicit`
   N); then it samples `CLOCK_REALTIME − CLOCK_MONOTONIC` once per second for
   10 minutes and passes if no change between consecutive samples exceeds
   1 ms. If it fails, nothing is recorded (the campaign script exits 4) and
   the user is told. Its output, `data/<campaign>-clockgate-<time>.txt` and
   `.tsv`, is committed with the campaign's records.
3. **The clock logged during every run.** `scripts/gen_dataset.sh` runs
   `scripts/clock_gate.py log` from before the collector starts until after
   it stops, into `<run>.clock` (one sample per second), and writes
   `clock_samples`, `clock_changes` (changes larger than 1 ms) and
   `clock_max_change_ms` into the run's `.run` record. These are records
   only: the two exclusion rules decide, unchanged.
4. **The version lines** of Amendment 2, section 5 (section 5 below).

The commits are listed in section 6.

## 4. Seed 200 again

- Seed 200 is recorded again, under the prefix `m5b-cal2`
  (`sudo CAMPAIGN=m5b-cal2 scripts/m4_campaign.sh 200 200`, after
  `make run-egress` and a passing gate): `data/m5b-cal2-fifo-200.*`,
  `data/m5b-cal2-prio-200.*`. Same program, traffic, settings and order as
  the first attempt.
- The same two checks, the same pass rules: the calibration checks of
  Amendment 1, section 4 (`analysis/m4/calibrate.py data/m5b-cal2-fifo-200
  data/m5b-cal2-prio-200 --out data/m5b-cal2-calibration`) and the
  egress-counter check (`score.py --seed200`, which reads the new prefix and
  writes `data/m5b-cal2-seed200.*`; `freeze_egress.py --recorded` reads that
  file; commit `d4a3cb3`). The failed attempt's files are not overwritten.
- Seed 200 stays the calibration seed and is never scored. If a calibration
  check fails again, nothing more is recorded and the user is told. If both
  checks pass, the order of Amendment 2, section 6 continues from its step 2.

## 5. The missing version lines

Amendment 2, section 5 lists seed 200 among the runs whose `.run` records
carry the kernel, BMv2, p4c and bpftool versions, and section 8 says the code
for it is committed before seed 200. The first attempt was recorded before
that change, and its records have no version lines; they are not edited. The
versions installed when this note was written: kernel
5.15.167.4-microsoft-standard-WSL2; BMv2 1.15.6-0bf80968; p4c-bm2-ss 1.2.5.17
(SHA 4eb5f4d020); bpftool v7.4.0 with libbpf v1.4
(`/usr/lib/linux-tools/6.8.0-151-generic/bpftool`). Seed 200's second attempt
and every later run carry the lines.

## 6. Code, committed before seed 200 is recorded again

All scoring code for Milestone 5 now exists; no fresh run exists. Each commit
passed the tests named in it.

- Amendment 2, section 8: P5 as non-inferiority and P5b, both judged at both
  offset bounds, `ba25905`; the FA-egress − FA contrast, `d4e4d7e`; the
  version lines, `2955e42`.
- This amendment: the gate script `scripts/clock_gate.py`, `afd39e2`; the
  gate step in `scripts/m4_campaign.sh`, `819188f`; the per-run clock log in
  `scripts/gen_dataset.sh`, `2955e42`; the seed-200 check reading `m5b-cal2`,
  `d4a3cb3`.
- Also: the seed-200 rule text printed "95%%" and "99%%", fixed in `cf3f57e`
  (the first attempt's outputs keep the old text). `tests/test_m5_freeze.py`
  checked that no Campaign B seed appears in any `.run` file, which seed
  200's first attempt (`e1d2fa6`) made fail; it now checks the runs recorded
  outside Milestone 5, `b667884`.
- The report: the clock rate under limitations, `685bcf5`.
