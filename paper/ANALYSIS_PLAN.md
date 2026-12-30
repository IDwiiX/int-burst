# Workshop paper, Phase 1: analysis plan

Written 2026-12-08 and committed before any analysis below is run. Phase 1
uses only data that are already recorded: no recording, no sudo. The report
(`report/`) is not changed.

## The claim these analyses serve

Whether in-band telemetry can warn of a queue build-up in time depends on
where a signal is read and on which clock the warning is scored, not on how
fast the probe travels. Machine learning is the tool for judging the signals,
not the contribution.

Evidence order: Milestone 5 (fresh seeds, clock-gated, pre-specified) is the
primary evidence. Milestone 4 is where the account was found. Milestone 3
appears only for the predictor comparison and the corrected deadline recheck;
no analysis below uses it.

## Status of every result

Every number Phase 1 produces is **exploratory**: decided after the data were
seen. None changes a registered verdict of Milestone 4 or 5. Every output JSON
carries `"exploratory": true`, `"changes_registered_verdict": false`, the
script that wrote it, the commit it ran at, and its inputs.

## Conventions

- Scripts: `paper/analysis/*.py`, run from the repository root with
  `.venv/bin/python`. They import the existing code (`analysis/m4`,
  `analysis/m5`, `analysis/ml`) and change none of it.
- Tests: `paper/tests/test_*.py`, written before the code they test.
- Outputs: `paper/results/<name>.json`, vector figures `paper/figs/<name>.pdf`,
  and one paragraph per analysis in `paper/PHASE1.md`, every number traced to
  a file.
- Frozen files are only read: `data/m5-thresholds*.json`, `data/m5-models/`,
  `analysis/m4/frozen.json`.
- Seed sets:
  - M4 test: the 10 test seeds of `data/m4-split.json`.
  - M4 all: its 27 kept seeds, the seeds Milestone 5 froze on.
  - M5 A: seeds 201–220 (`data/m5-*`, unchanged program), 20 kept.
  - M5 B: seeds 231–250 (`data/m5b-*`, counter also read at egress), 20 kept.
- Scorer: unless stated, the in-hand clock of Milestone 5
  (`explore_inhand.on_hand_clock` + `cells.score`). Lower offset bound, with
  the upper one reported where the registered analysis reports it. h = 10
  (20 ms) and h = 25 (50 ms); Δ = 2 ms is the probe period.
- Wherever thresholds are re-chosen, the rule is the freeze's: the 27 M4
  seeds, the frozen 5 folds by seed (`data/m5-thresholds.json`), best pooled
  F1 at the lower bound, ties to the lower threshold. Then M5 is scored once.
- Intervals, where needed: per-seed paired differences, percentile bootstrap
  (10,000 resamples, generator seed 0) and t-based 95% intervals, as
  registered.
- Machine: run jobs one at a time (no parallel LightGBM).

---

## 1. Age model

**Derivation.** Take a burst with onset o on s1's clock and bound b (offset
off_b, collector minus switch). Let j be the newest probe whose report is in
hand before the onset (k_j < o + off_b, where k_j is the collector receive
time). Write:

- R = (o + off_b) − k_j, the time since that report arrived;
- d = k_j − off_b − e_j, the path delay from s1's egress to in hand;
- W = e_j − i_j, the probe's stay at s1 (ingress stamp to egress stamp);
- S = e_j − ld_j (prio only), how old the last data departure was when the
  probe left.

Then a reading taken at egress (FQ, FA-egress) is d old when in hand, and R + d
old at the onset. A reading taken at ingress (FA, PA) is W + d old when in hand,
and R + W + d at the onset. PQ's reading (`last_data_ts`) is R + S + d old at
the onset. Per burst, these are identities.

**Prediction.** It uses no onset-conditioned value:
- d̂ is the median of d over all received probes of the seed set.
- R̂ = Δ/2 = 1 ms: reports arrive about once per probe period.
- Ŵ: in FIFO, Q/μ = 20/750 s = 26.7 ms (closed form), and empirically the
  median W of all probes whose own reading is Q − 1 (a probe that leaves just
  below Q). In prio, the median W of all probes.
- Ŝ = 1/(2 × 250 pkt/s) = 2 ms, half the data departure gap in prio.

The predicted median age per cell is the sum of its terms. It is compared with
the measured median age at the onsets (`explore_inhand.info_age`), per cell
(FQ, FA, PQ, PA, FA-egress), seed set (M4 test, M5 A, M5 B) and bound. The
onset-conditioned medians of R, d, W and S are reported next to them, to show
where any gap comes from.

**Send-time anchor.** An alarm from probe j sent at s_j is in hand at
s_j + L_j, where L_j = a_j + W_j + d_j and a_j is the time from the sender to
s1's ingress. The registered scorer counts it for onset o only if
o − s_j ≤ hΔ (the send-time window) and s_j + L_j < o (in hand in time). A
necessary condition is therefore L_j < hΔ, which is about W + d < hΔ. A FIFO
probe sent just before an onset waits W ≈ Q/λ, so at h = 10 no probe can meet
the condition: that is the registered ceiling. The in-hand clock asks only
that the alarm be in hand in [o − hΔ, o), and W does not enter. The analysis
reports:
- the charged lag L at alarms against the age of the reading in hand (d), on
  the M4 test seeds;
- the h at which the model says FIFO can first warn, h* = (â + Ŵ + d̂)/Δ.
  Item 2 then compares h* with the measured ceiling.

- Inputs: `data/m4-{fifo,prio}-*.csv` (M4 test), `data/m5-*`, `data/m5b-*` (s1
  hop rows), and the existing measured ages in `data/m5-result.json`,
  `data/m5b-result.json` and `data/m4-explore.json`, which must be reproduced
  first.
- Output: `paper/results/age_model.json`.
- Sentence: *"A reading taken at egress is one path delay old when it is in
  hand, and one taken at ingress is older by the probe's queue wait. This
  two-term model predicts every cell's median information age at the onsets
  within X ms, on Milestone 4's test seeds and on both fresh campaigns."*

## 2. Anchor figure

The same alarms are scored twice, at h = 1 … 40 (2–80 ms): once with the
send-time anchor (the registered Milestone 4 scorer, `cells.score` on the
run) and once on the in-hand clock. To keep the alarms the same at every h,
each cell uses one alarm series: Milestone 4's frozen h = 25 predictor, with
its frozen threshold. LightGBM is refitted on the 17 training seeds, exactly as
`evaluate_m4` does (2 fits). EWMA+slope and Holt go in the JSON.

- Cells: FQ and PQ, on the M4 test seeds, lower bound.
- Curves:
  - the in-time share (send-time anchor; 1 by construction on the in-hand
    clock, drawn as a reference);
  - pooled lag-adjusted F1 under both anchors;
  - the ceiling (`cells.warnable`) under both anchors, with h* from item 1
    marked.
- Inputs: `data/m4-*` (train and test seeds), `analysis/m4/frozen.json`.
- Outputs: `paper/results/anchor.json`, `paper/figs/anchor.pdf`.
- Sentence: *"Scored from the send time, the same FIFO alarms look late at
  every horizon below W + d ≈ X ms. Scored on the clock on which they are in
  hand, they are not, and FIFO and the priority lane converge."*

## 3. Margin sensitivity (P1, P5)

From the registered per-seed differences, with no rescoring. For each margin
m in {0.03, 0.05, 0.10}:
- P1: PQ − FQ within [−m, +m], at h = 10 and 25, lower bound.
- P5: FA-egress − FQ with its lower end above −m, at h = 10 and 25, both bounds.
- For information: P5 under its first, equivalence wording.

Both intervals must satisfy the rule, as registered. For each prediction,
also report the smallest margin at which it holds: the largest |interval end|
for equivalence, and minus the lowest lower end for non-inferiority. The same
is done for the six secondary settings, as counts of entries that hold.

- Inputs: `data/m5-result.json`, `data/m5b-result.json`.
- Output: `paper/results/margins.json`.
- Sentence: *"P1's equivalence holds at the registered margin of 0.05 and at
  0.10; at 0.03 it holds only at 20 ms. P5's non-inferiority holds at every
  margin tried."*

## 4. Multiplicity (Holm)

**Family.** The six registered predictions of Milestone 5: P1, P2, P3, P4, P5
and P5b. A prediction passes only if all its entries hold (horizons; for P5
and P5b also bounds). It is tested as an intersection–union test: its p-value
is the largest of its entries' p-values. For an entry:
- equivalence (P1) takes TOST, the larger of the two one-sided p-values;
- non-inferiority, "below 0", "above 0" and "above 10 ms" take the one-sided
  p-value against the rule's boundary.

There are two kinds of p-value, as there are two kinds of interval:
- t-based, from the per-seed differences;
- bootstrap: (number of resampled means on the wrong side of the boundary +
  1) / (10,000 + 1), using the registered resamples.

Holm's step-down runs over the six at one-sided α = 0.025, the level that
corresponds to the registered two-sided 95% intervals; α = 0.05 is reported
too. A prediction survives if it is rejected under both kinds of p-value.
Variant: the family without P5b (registered as secondary).

- Inputs: `data/m5-result.json`, `data/m5b-result.json` (per-seed differences
  and ages).
- Output: `paper/results/holm.json`.
- Sentence: *"All six predictions (or: all but P1) survive a Holm correction
  across the family of six."*

## 5. Lost probes: dropped instead of carried forward

Today a lost probe holds the previous probe's values (`cells.fill`). Its
lags, EWMAs and rolling windows therefore count the missing sample, and it
raises no alarm. In this variant, each cell's features and baseline forecasts
are computed on the sequence of received probes only. Scores are mapped back
to the received samples, and lost samples still raise no alarm. The frozen
models and thresholds are applied unchanged, and the in-hand scorer is the
registered one.

- Contrasts: P1 (PQ − FQ) and P2 (FA − FQ) on M5 A; P5 (FA-egress − FQ) and
  FA-egress − FA on M5 B. LightGBM primary, both bounds, both horizons, both
  intervals, next to the registered values. Probe loss per cell and how much
  of it falls inside bursts are also reported.
- Inputs: `data/m5-*`, `data/m5b-*`, `data/m5-thresholds*.json`,
  `data/m5-models/`.
- Output: `paper/results/missing.json`.
- Sentence: *"Dropping lost probes instead of carrying their last value
  forward moves no registered contrast by more than X F1 and changes no
  verdict."*

## 6. Burst definition (only if time allows)

One parameter at a time, the others at their registered values (Q = 20,
k = 5 grid points = 10 ms, m = 50 grid points = 100 ms):
- Q in {15, 25};
- k in {3, 10} (6 and 20 ms);
- m in {25, 100} (50 and 200 ms);
- the registered setting is re-run as a check.

For each setting, the ground truth of every run is relabelled, thresholds are
re-chosen by cross-validation on the 27 M4 seeds, and M5 A and B are scored
once.

**LightGBM.** A refit is 6 fits per cell and horizon, at about 10–20 s each,
for 5 cells and 2 horizons, so about 15 minutes per setting and 1.5 hours for
6 settings. That is over the one-hour limit, so **only EWMA+slope and Holt are
used**, and this is stated with the result. If the measured time of the first
setting's refits says otherwise, this is revisited and noted.

- Contrasts: PQ − FQ, FA − FQ, P3, FA-egress − FQ, FA-egress − FA, with the
  registered rules applied as exploratory checks.
- Inputs: `data/m4-*` (27 seeds), `data/m5-*`, `data/m5b-*`.
- Output: `paper/results/burstdef.json`.
- Sentence: *"The ordering of the cells does not depend on the burst
  definition: over Q from 15 to 25, a minimum length of 6 to 20 ms and a merge
  gap of 50 to 200 ms, FA − FQ stays below 0 and FA-egress − FQ stays above
  −0.05."*

## 7. Simple baselines on Milestone 5 (FIFO)

All on M5 FIFO runs, with the in-hand scorer and thresholds chosen by the
freeze's rule on the 27 M4 seeds, at h = 10 and 25, both bounds. The baselines
are:

- **Polling.** The queue-side reading (FQ's W) is subsampled every probe
  (2 ms, the reference), every 50th probe (100 ms) and every 500th (1 s).
  Alarm: polled W ≥ ℓ, with ℓ in 1 … 64 chosen by CV. A poll whose probe was
  lost gives no reading. M5 A.
- **Reactive.** Alarm once the reported W reaches Q = 20 (no CV). F1 and the
  median delay from the onset to the first report of W ≥ Q in hand. M5 A.
- **Fluid model.** V̂(t + hΔ) = V(t) + (λ̂(t) − μ)·hΔ, with:
  - V the virtual backlog;
  - λ̂ the EWMA (α = 0.2) of the arrival rate;
  - μ = 250 pkt/s, the data service rate that `cells.virtual_backlog` uses.

  Alarm: V̂ ≥ ℓ and λ̂ > μ, ℓ by CV. It needs the arrival counter, so it is run
  on the counter read at ingress (FA) and at egress (FA-egress), on the same
  M5 B FIFO runs.
- **Reference:** FQ LightGBM (frozen), on the same runs.

Per-seed differences against FQ LightGBM, with both intervals.

- Inputs: `data/m4-*` (27 seeds), `data/m5-*`, `data/m5b-*`, the frozen FQ
  models.
- Output: `paper/results/baselines.json`.
- Sentence: *"Polling the queue every 100 ms or every second, or reacting once
  it reaches Q, gives F1 of at most X at 20 and 50 ms. A fluid model on the
  counter read at egress reaches Y, against Z for the learned predictor."*

## 8. Curves on Milestone 5

With the frozen LightGBM models, h = 10 and 25, lower bound, pooled over the
seeds:
- **Precision–recall curves.** The alarm threshold is swept over score
  quantiles (alarm share 10⁻⁴ … 0.5 of received probes outside bursts), with
  the frozen operating point marked. Recall at a few fixed precisions goes in
  the JSON.
- **Lead-time CDFs** at the frozen thresholds: onset − time in hand of the
  first alarm in the window, over the predicted bursts.
- Cells: FQ, PQ and FA (M5 A); FA-egress and its paired FQ (M5 B).

- Inputs: `data/m5-*`, `data/m5b-*`, `data/m5-thresholds*.json`,
  `data/m5-models/`.
- Outputs: `paper/results/curves.json`, `paper/figs/pr.pdf`,
  `paper/figs/lead_cdf.pdf`.
- Sentence: *"The ordering FQ ≈ PQ ≈ FA-egress > FA holds along the whole
  precision–recall curve, not only at the frozen threshold. The median lead
  is X–Y ms."*

## 9. Sampling rate (only if time allows)

Probes are thinned offline from 500 Hz to 250, 100 and 50 Hz, keeping every
2nd, 5th or 10th sample:
- Telemetry signals are rebuilt from the kept probes. V and the rate use the
  counter difference between kept probes.
- Ground truth stays at full resolution.
- Horizons stay at 20 and 50 ms, so h in samples becomes 10/f and 25/f.

EWMA+slope (α per sample unchanged) and Holt (the parameters of the same ms
horizon) are used, with thresholds re-chosen per rate on the thinned 27 M4
seeds, and thinned M5 A and B scored once. LightGBM is not refitted: 3 rates
would take more than an hour, the same estimate as in item 6. This is labelled
**sampling rate, not probe overhead**: the testbed's load is not changed.

- Inputs: as in item 6.
- Output: `paper/results/sampling.json`.
- Sentence: *"Thinning the probes from 500 to 50 Hz lowers the queue-side F1
  from X to Y; the ordering of the cells is (or is not) kept."*

---

## Time estimate

Rough, in wall-clock time on this machine; compute runs one job at a time.

| Item | Coding and checking | Compute |
|---|---|---|
| Plan | 0.5 h | – |
| 1 Age model | 1 h | ~5 min |
| 2 Anchor figure | 1 h | ~5 min (2 LightGBM fits) |
| 3 Margins | 0.3 h | seconds |
| 4 Holm | 0.5 h | ~1 min |
| 5 Lost probes | 0.75 h | ~5 min |
| 7 Baselines | 1.25 h | ~15 min |
| 8 Curves | 0.75 h | ~5 min |
| PHASE1.md | 0.75 h | – |
| **Core (1–5, 7, 8)** | **~7 h** | |
| 6 Burst definition (baselines only) | 1 h | ~40 min |
| 9 Sampling rate (baselines only) | 1 h | ~25 min |
| **All** | **~9.5 h** | |

LightGBM refits for items 6 and 9 would add about 1.5 h and 1 h of compute
respectively. Both are over the one-hour rule, so they are not planned.

Order: 3, 4 (no rescoring), then 1, 2, 5, 8, 7, then 6 and 9 if time allows.
Then `paper/PHASE1.md`, and stop.

---

# Additions of 2026-12-31 (after an outside review)

Written and committed before either is run. Both are **exploratory** and
change no registered verdict. The conventions above apply.

## 10. Age model: a second prediction of the FIFO wait

Item 1 predicted the FIFO wait as Ŵ = Q/μ = 26.7 ms and missed the measured
21.5 ms by about 5 ms. The review points out why: a probe that leaves D
packets behind waited exactly as long as those D packets took to arrive, so
W = D/λ, where λ is the total arrival rate (probes and data) during its wait.
Q/μ holds only if λ = μ, and a queue that is filling has λ > μ.

- λ̂: the median of D/W over the onsets of the 27 M4 FIFO seeds, D and W being
  those of the newest probe in hand before the onset. D̂ = Q − 1 = 19.
- It predicts FA's median age at the onsets of M5 A and M5 B, at both bounds:
  R̂ + d̂ + D̂/λ̂.
- On the seeds λ is taken from, this is an identity. It is therefore not
  reported for the M4 test seeds, which are among the 27.
- What it is: a carry-over of one measured rate from E2 to E3, with the same
  traffic generator. It is not a prediction from first principles.
- Q/μ stays in the output and in the paper, as the first attempt.
- Expected, from the published medians: λ about 890 pkt/s and W about 21.4 ms.
- Check: every number already in `paper/results/age_model.json` is reproduced
  exactly.
- Output: new keys in `paper/results/age_model.json` (`arrival_rate`,
  `FA (D/lambda)`).

## 11. An independent simulation of the testbed

`paper/analysis/replica_sim.py` is the reviewer's packet-level simulation. It
takes the background schedules and the labelling rule from this repository and
writes everything else from the paper's description. It has no BMv2, no WSL2,
no stalls and no clock error.

- Use: one claim only, in the threats section. If the simulation gives similar
  build-up counts and a similar read-point effect (fluid model, egress minus
  ingress counter), the platform did not create them.
- Its numbers are called a simulation wherever they appear, and never a
  measurement. Its other outputs (enqueue depth, hop latency, low probe rates,
  a second hop) are not used in the paper.
- Known difference: a lane probe spends 0.1 ms in s1, against 0.7 ms measured.
  This affects the lane's ages, not the FIFO results used here.
- Output: `paper/results/replica_sim.json`.

---

# Stage 2, written 2026-12-31

Written and committed before the script exists or anything below is run.
**Exploratory**: every seed has been read before. No registered verdict
changes. The conventions at the top of this file apply.

## 12. Which fields are old?

**Question.** The paper's rule says that a value is as old as the moment it
describes. So far only one arrival-side value was tested: our own counter,
read at ingress. Hop latency is a standard INT field. It is read at egress but
describes the arrival, because a probe's wait is set by the queue it found. Does
it behave like the ingress counter?

**Runs.** Thresholds and LightGBM fits: the 27 M4 FIFO seeds. Scored once: the
FIFO runs of M5 A and M5 B.

**Fields.**

| Field | Signal | Describes |
|---|---|---|
| Dequeue depth | `W` | departure |
| Hop latency | `delay` x 750 pkt/s, in packets | arrival |
| Ingress counter | `V`, `rate` | arrival |
| Egress counter | `Ve`, `rate_e` | departure |

Campaign A never recorded the egress counter (`arr_since` is there but is 0
throughout), so the egress counter is scored on Campaign B only. On the M4 seeds
it is interpolated, as in the FA-egress freeze.

**Predictors.**
- EWMA+slope and Holt on each field alone (`W`, hop latency, `V`, `Ve`), levels
  1 to 64, the freeze's rule. On `W`, `V` and `Ve` this must give the frozen
  thresholds and the registered F1 again.
- The fluid model on both counters, as in item 7, which it must reproduce.
- LightGBM. FQ's frozen model uses depth and delay together, so it cannot
  separate them. Two refits on the M4 seeds: depth only and hop latency only,
  with the same columns for each (lags, EWMAs, slopes, rolling statistics,
  samples since the value was last at least 20). Settings, folds, target and
  threshold rule are the freeze's. The frozen models are not changed; their
  registered scores are quoted next to the refits.

**Can software undo the age?** The collector knows each probe's wait.
- Fluid model on the ingress counter, projected over hΔ + wait, not hΔ.
- LightGBM on the ingress counter plus the wait, which enters like any other
  signal (its 35 columns, not one). This is the choice most favourable to the
  correction.

**Metrics.** In-hand clock, h = 10 and 25, lower bound first, upper bound
reported. Per field and predictor: pooled F1, precision, recall; median lead;
alarm episodes and false episodes per hour. An episode is a set of alarms
outside build-ups less than 100 ms apart, as in the scorer. It is false if none
of its alarms has an onset within hΔ after it.

**Age.** The median age at the onset follows from the moment a field is said to
describe, so it is not evidence that the field describes that moment. That is
checked separately: for the newest probe in hand at each onset, hop latency in
packets is compared with the backlog on s1's clock when that probe entered the
queue and when it left. If it describes the arrival, it matches the first.

**A caveat known in advance.** In FIFO the ground truth is built from the
dequeue depth itself. Depth may therefore look better than it would against an
independent truth. The egress counter is not part of the truth, so hop latency
is compared with it too (Campaign B).

**Statistics.** Per-seed paired differences of F1, percentile bootstrap (10,000)
and t-based 95% intervals: hop latency - depth, hop latency - ingress counter,
hop latency - egress counter (B), corrected - uncorrected, and egress - corrected
(B).

**A number the paper needs.** The median backlog 5, 12.8, 20 and 50 ms before an
onset, on the ground-truth grid, per campaign.

**Expected, from the simulation.**

| Quantity | 20 ms | 50 ms |
|---|---|---|
| Hop latency - depth, EWMA+slope | -0.47 | -0.21 |
| Fluid model, corrected - uncorrected | +0.05 | +0.01 |

Backlog before an onset: 19, 17, 16 and 10 packets. The simulation makes no
prediction for LightGBM.

**How the result is read**, fixed now, at the lower bound:
- *Hop latency loses clearly*: for all three predictors, at both horizons and in
  both campaigns, both intervals of hop latency - depth lie below -0.05. The rule
  then covers a standard INT field.
- *The age account is incomplete*: the mean loss is under 0.05 for any predictor,
  horizon and campaign. Then stop and find out why before anything else.
- Anything between is *mixed* and reported per predictor.
- *Software undoes the age*: in Campaign B, a correction closes more than half of
  the gap between the ingress and the egress counter, at both horizons, for the
  fluid model or for LightGBM.

- Script: `paper/analysis/field_time.py`, tests in `paper/tests/test_field_time.py`.
- Output: `paper/results/field_time.json`, one paragraph in `paper/PHASE1.md`.
- Nothing goes into the paper in this stage.
