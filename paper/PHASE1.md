# Phase 1: analyses on existing data

Everything here is **exploratory**. It was decided after the data were seen,
under the plan in `paper/ANALYSIS_PLAN.md`, which was committed in `f7badb9`
before any analysis ran. It changes no registered verdict of Milestone 4 or 5.
No run was recorded and nothing needed sudo.

- Evidence order: Milestone 5 first (fresh seeds, clock-gated, pre-specified),
  Milestone 4 where the account was found. Milestone 3 is not used in
  Phase 1.
- Numbers: every number below is read from a file in `paper/results/`. Its
  source is given as `file: key/key/...`. Derived numbers (a difference, a
  product) say how they were derived.
- Terms: "build-up" is a labelled queue build-up (W ≥ Q = 20 packets for at
  least 10 ms, gaps under 100 ms merged). The onset is its start.
- Defaults: unless stated, numbers are at the lower clock-offset bound, with
  the in-hand scorer, at h = 10 (20 ms) and h = 25 (50 ms).

The scripts are in `paper/analysis/` and their tests in `paper/tests/`. Each
script that rescores runs checks that it reproduces the registered numbers it
starts from, and every one did exactly (the `reproduction` keys of each file).
The margin and Holm scripts only read the registered intervals. Reproduce from
the repository root, one at a time (`.venv/bin/python paper/analysis/<name>.py`):
`margins`, `holm`, `age_model`, `anchor`, `fig_anchor`, `missing`, `curves`,
`fig_curves`, `baselines`, `burstdef`, `sampling`, `field_time` (13 minutes).

---

## 1. Age model

**Derivation.** For each build-up, take the newest probe in hand before the
onset. Its reading's age at the onset splits into:
- R, the time since its report arrived;
- d, the path delay from s1's egress to the collector;
- W, its stay at s1, for a reading taken at ingress.

So a reading taken at egress is R + d old, and one taken at ingress is
R + d + W.

**Prediction.** It is built from a-priori terms only:
- d̂ = 2.12 ms, the median path delay over all probes;
- R̂ = 1 ms, half the probe period;
- Ŵ = Q/μ = 26.7 ms.

**Fit on Milestone 5 Campaign A.** The predicted median ages, against the
measured ones:

| Cell | Predicted (ms) | Measured (ms) |
|---|---|---|
| FQ | 3.12 | 4.03 |
| PA | 3.84 | 4.79 |
| PQ | 5.14 | 5.30 |
| FA | 29.78 | 24.97 |

The egress-read and lane cells are within 1 ms, and the ingress-read cell is
4.8 ms too old. Each cell's error is the same within 0.32 ms on Milestone 4's
test seeds and on Campaign B. There, FA-egress is measured equal to FQ
(4.10 ms), as a reading taken at egress must be.

**Where the error comes from.** The components at the onsets name the two
terms:
- R is 1.84 ms, not 1. The onset sits on a 2 ms grid at or after the reading
  that defines it, so the newest report in hand is usually the one before.
- W is 21.5 ms, not Q/μ. The probe in hand at an onset had read 19 packets
  (median; p10 18) and left a queue that was still filling. It had waited
  behind about 16 packets (21.5 ms × 750 pkt/s), not 20. The planned
  empirical estimate, the median stay of all probes reading Q − 1 (27.2 ms),
  is worse, because it mixes filling and draining queues.

At the upper bound the egress cells are predicted within 0.1 ms (FQ 1.33
against 1.41). PQ is 1.8 ms too young there, because its last data departure
is 3.1 ms old at the onsets, not 2.

**A second prediction of W (added 2026-12-31, plan item 10).** A probe that
leaves D packets behind waited while they arrived, so W = D/λ, with λ the
total arrival rate during its wait. At the onsets of the 27 M4 FIFO seeds,
λ̂ = 885 pkt/s (903 at the upper bound), so with D̂ = Q − 1 = 19, Ŵ = 21.5 ms
(21.0). FA's predicted median age is then 24.6 ms on M5 A and 24.7 ms on M5 B,
against 25.0 ms measured on both: 0.4 ms too young at most (0.7 ms at the upper
bound), where Q/μ is 4.8–5.0 ms too old. λ̂ is a rate measured on other seeds of
the same traffic, not a derivation, and on its own seeds it would be an
identity, so it is not applied to M4 test. Sources: `age_model.json`:
`arrival_rate`, `sets/M5 */cells/FA/*/{predicted,error}/FA (D/lambda)`.

**The send-time anchor.** A probe sent at s is in hand at s + L, with
L = a + W + d. The registered scorer needs L < o − s ≤ hΔ, so in effect
W + d < hΔ. In FIFO, the probes sent in the 20 ms before an onset have a median
L of 28.3 ms, while their reading is 2.1 ms old when in hand (d). The anchor
charges the wait W against the window although the reading is fresh. As a
result, 1 of 656 build-ups had such a probe in hand in time, against 648 of 650
in prio, where L = 3.1 ms. With a 50 ms window it is 654 of 656. The model puts
the FIFO threshold at h* = (a + W + d)/Δ = 14.4 (29 ms) with W = Q/μ, or
(0.10 + 21.49 + 2.12)/2 = 11.9 (24 ms) with the W measured at onsets. Item 2
measures where it really is.

**Sentence it supports:** *"A reading taken at egress is about one path delay
old when in hand; one taken at ingress is older by the probe's own queue wait.
On fresh seeds this predicts the median age at the onsets within 1 ms for
every egress-read or lane cell. For the ingress-read cell it is within 5 ms:
the probe in hand at an onset has waited 21 ms behind a filling queue, not
Q/μ = 27 ms. The same wait, charged against a window counted from the send
time, is the apparent lag."*

Sources: `age_model.json`:
- `sets/<set>/cells/<cell>/{lo,hi}/{predicted,measured_median,error}`;
- `sets/<set>/modes/<mode>/by_bound/<b>/{a_priori,at_onsets,window,h_star}`;
- `reproduction_exact` (measured ages = `data/m4-explore.json`,
  `data/m5-result.json`, `data/m5b-result.json`).

## 2. Anchor figure

**Setup.** The same alarms are scored twice, at h = 1 … 40: Milestone 4's
frozen h = 25 EWMA+slope, at levels 24 (FQ) and 23 (PQ), on its 10 test seeds
(`paper/figs/anchor.pdf`).

**Send-time anchor.** FQ's in-time share is 0 up to h = 10, which is the
registered ceiling of 1 of 318. It then rises:

| h | 11 | 12 | 13 | 14 | 16 | 25 |
|---|---|---|---|---|---|---|
| FQ in-time share | 0.04 | 0.21 | 0.59 | 0.77 | 0.90 | 0.97 |

The ceiling crosses 0.5 between h = 12 (24 ms) and 13 (26 ms). That lies
between the item 1 model's 11.9 (W at onsets) and 14.4 (W = Q/μ). PQ's share is
0.94 at h = 10.

**In-hand clock.** The in-time share is 1 by construction, and the ceiling is
0.97 (FQ) and 0.99 (PQ) from h = 2.

**F1 of the same alarms.** Moving from the send-time anchor to the in-hand
clock:

| Cell | h = 10 | h = 25 |
|---|---|---|
| FQ | 0.000 → 0.615 | 0.494 → 0.832 |
| PQ | 0.586 → 0.708 | 0.807 → 0.878 |

**The PQ − FQ gap.** Per seed, it falls from +0.586 [+0.559, +0.612] to
+0.091 [+0.069, +0.112] at h = 10, and from +0.314 [+0.277, +0.350] to
+0.046 [+0.022, +0.071] at h = 25 (t-based; the bootstrap is in the file).
Holt shows the same: +0.564 → +0.100 and +0.297 → +0.047. LightGBM keeps a
larger in-hand gap, +0.214 and +0.123, because Milestone 4 fitted it on the
send-time target. What remains of the gap is that of alarms tuned for the old
anchor. With thresholds chosen for the in-hand clock, PQ − FQ on fresh seeds
is the registered −0.006 and +0.031 (P1).

**Sentence it supports:** *"Scored from the send time, the same FIFO alarms
are in time for almost no build-up up to 20 ms. They reach half only at about
26 ms, where the window first exceeds the probe's wait plus the path delay,
and the lane looks 0.3–0.6 F1 better.
Scored on the clock on which they are in hand, the gap falls to 0.05–0.09 with
the same alarms."*

Sources: `anchor.json`:
- `cells/{FQ,PQ}/ewma_slope/lo/{send,hand}/[h-1]/{in_time_share,ceiling,f1}`;
- `contrasts/"<pred> lo <anchor> h=<h>"`;
- `h_star`;
- `reproduction_exact` (send-time F1 = `data/m4-test.json`, in-hand F1 =
  `data/m4-explore.json`, all three predictors and both bounds at h = 25).

## 3. Margin sensitivity (P1, P5)

**P1** (PQ − FQ, Milestone 5 Campaign A, lower bound) holds from a margin of
0.0494, the t-based upper end at h = 25 (0.0224 at h = 10). It therefore
passes at the registered 0.05 and at 0.10, and fails at 0.03 (h = 25 not
resolved).

**P5** (FA-egress − FQ, non-inferiority, both bounds) holds at every margin:
every lower end is above 0.

**P5 as first worded** (equivalence) needs 0.0667. It would pass only at 0.10.

**Secondary settings.** P1's rule holds in 1, 7 and 12 of its 12 secondary
entries at 0.03, 0.05 and 0.10. P5's holds in all 10 at every margin; its
upper-bound entries are judged, so they are not counted as secondary.

**Sentence it supports:** *"P1's equivalence passes the registered margin by
0.0006 and needs a margin of at least 0.049. P5's non-inferiority holds at any
margin, since every judged lower end of FA-egress − FQ is above 0."*

Sources: `margins.json`:
- `predictions/<P>/{critical_margin,entries,by_margin}`;
- `secondary/<P>/holding`.

## 4. Multiplicity (Holm)

**Family.** The six registered predictions, P1, P2, P3, P4, P5 and P5b. Each
gets one p-value: the largest over its entries, by intersection–union, with
TOST for P1.

**p-values.**

| | P1 | P5b | P5 | P2 | P3 | P4 |
|---|---|---|---|---|---|---|
| t-based | 0.0217 | 0.00098 | 4.0e-12 | 6.7e-11 | 5.8e-10 | 7.5e-27 |
| bootstrap | 0.0134 | ≈ 0.0001 | ≈ 0.0001 | ≈ 0.0001 | ≈ 0.0001 | ≈ 0.0001 |

Every bootstrap p-value except P1's is at the floor of 1/10,001.

**Holm.** At one-sided α = 0.025, the level of the registered two-sided 95%
intervals, all six survive under both kinds of p-value. They also survive at
α = 0.05, and in the family without P5b. P1 survives only as the last step,
where it is compared with α itself.

**Bonferroni.** At 0.025/6 = 0.0042 it would not keep P1: both 0.0217 and
0.0134 are above that. It keeps the other five.

**Sentence it supports:** *"All six registered predictions survive a Holm
correction over the family. P1, the narrowest, survives only because the
other five are rejected first."*

Sources: `holm.json`:
- `predictions/<P>/{p_t,p_boot,entries}`;
- `holm/{"all six","without P5b"}/{0.025,0.05}/{survives,bonferroni_survives}`.

## 5. Lost probes: dropped instead of carried forward

**Where probes are lost.** Only in FIFO: 4,082 of 900,000 (0.45%) in Campaign
A and 4,615 (0.51%) in Campaign B, at most 0.94% in one run. Of these, 4,082
and 4,613 were due inside a build-up, while the queue was full. The prio runs
lost none, so PQ and PA cannot change.

**Effect on the contrasts.** Building each cell's features on the received
probes only, instead of holding the last value, moves no contrast by more than
0.0011 F1:

| Contrast (h = 25, lower bound) | Carried | Dropped |
|---|---|---|
| P1 (PQ − FQ) | +0.0309 | +0.0320 |
| P2 (FA − FQ) | −0.1499 | −0.1488 |
| P5 (FA-egress − FQ) | +0.0546 | +0.0539 |
| FA-egress − FA | | unchanged |

At h = 10 every contrast is unchanged.

**The registered rules still hold in every entry.** P1 has the least room. Its
t-based upper end at h = 25 moves from 0.0494 to 0.0498, still inside 0.05.
With values carried forward, the script reproduces the registered per-seed F1
exactly.

**Sentence it supports:** *"Probes are lost only when the FIFO queue is full
(0.5%). Dropping them instead of carrying their last value forward moves no
registered contrast by more than 0.001 F1 and changes no verdict, although
P1's interval then clears its margin by only 0.0002."*

Sources: `missing.json`:
- `loss/<A|B>/<cell>`;
- `contrasts/"<contrast> h=<h> <b>"/{carried,dropped,shift}` (with `holds`);
- `max_abs_shift`;
- `reproduction`.

## 6. Build-up definition

**Setup.** One parameter changes at a time. EWMA+slope and Holt only: a
LightGBM refit was estimated at about 80 minutes for the six settings, over
the one-hour limit. For each setting, thresholds were re-chosen on the 27
Milestone 4 seeds and Milestone 5 scored once. The registered setting
reproduces the frozen levels and the registered EWMA+slope and Holt contrasts
exactly. Campaign A's FIFO runs hold 656 build-ups as registered, from 559
(Q = 25) to 795 (Q = 15).

**Results.** Over 7 definitions × 2 predictors × 2 horizons (28 entries,
lower bound):

| Check | Holds in | Range |
|---|---|---|
| FA − FQ below 0 | 28 of 28 | means −0.52 to −0.12; highest interval end −0.099 |
| (FQ − FA) − (PA − PQ) above 0 | 28 of 28 | |
| FA-egress − FQ above −0.05 | 28 of 28 | lowest lower end −0.011 |
| FA-egress − FA | (no rule) | at least +0.121 |
| PQ − FQ within ±0.05 (P1) | 20 of 28 | |
| FA-egress − FQ above 0 (P5b) | 17 of 28 | |

Where P1 fails:
- Holt at h = 10 under five of the seven definitions, including the
  registered one (+0.041, already a registered secondary result);
- h = 25 with Q = 25 (EWMA+slope +0.038, Holt +0.041);
- EWMA+slope at h = 25 with k = 10 (+0.028, t-based upper end 0.051).

At the upper bound, P1 holds in 26 of 28 and P5b in 10 of 28; the other
checks hold in all 28.

**Sentence it supports:** *"Over Q from 15 to 25 packets, a minimum length of
6 to 20 ms and a merge gap of 50 to 200 ms, the counter read at ingress stays
worse than the queue reading and the counter read at egress stays not worse.
The lane's equivalence (P1) and FA-egress's advantage (P5b) depend on the
definition and the predictor."*

Sources: `burstdef.json`:
- `settings/<name>/{bursts,checks/"<pred> <check> h=<h> <b>",thresholds}`;
- `reproduction_exact`.

## 7. Simple baselines on Milestone 5 (FIFO)

**Setup.** Thresholds were chosen by the freeze's rule on the 27 Milestone 4
seeds, then Milestone 5 was scored once. The reference is FQ LightGBM, F1
0.877 at h = 10 and 0.858 at h = 25 on Campaign A, and 0.885 and 0.872 on
Campaign B. F1 at h = 10 and h = 25:

| Baseline | Runs | h = 10 | h = 25 |
|---|---|---|---|
| Fixed level on FQ's reading, every probe (2 ms) | A | 0.458 | 0.536 |
| Same, polled every 100 ms | A | 0.149 | 0.260 |
| Same, polled every 1 s | A | 0.031 | 0.067 |
| Reactive (alarm once W reaches Q) | A | 0.274 | 0.293 |
| Fluid model, counter read at egress | B | 0.856 | 0.866 |
| Fluid model, counter read at ingress | B | 0.465 | 0.660 |

**Polling.** Per seed, against FQ LightGBM, polling every second loses
−0.842 [−0.871, −0.813] at h = 10.

**Reactive detector.** Its report of W ≥ Q is in hand a median 0.8 ms after
the onset (p10 −6.2 ms: some build-ups touch Q before they last 10 ms).

At the upper bound its F1 is 0.745 and 0.768, but it falls to 0.238 and 0.257
once a lead of 2 ms is required. There, the scorer credits the reading that
defines the onset, which can be in hand just before the onset's 2 ms grid
point.

This is a property of the in-hand scorer at the upper bound, and the paper
should say so. The registered lower bound, and the lead ≥ 2 ms secondary
setting, guard against it.

**Fluid model.** On the counter read at egress it is within 0.03 of FQ
LightGBM: −0.029 [−0.045, −0.013] and −0.008 [−0.030, +0.014] (t-based).

The same model on the same runs, with only the read point changed, gives
egress − ingress = +0.387 [+0.367, +0.407] and +0.205 [+0.184, +0.226]
(t-based; the bootstrap intervals are in the file).

**Sentence it supports:** *"Polling the queue every 100 ms or every second
gives F1 of at most 0.26 at 20 and 50 ms, and reacting once it reaches Q gives
at most 0.29. A fluid model on the arrival counter reaches 0.86–0.87 when the
counter is read at egress, within 0.03 of the learned predictor, but only
0.47–0.66 when the same counter is read at ingress."*

Sources: `baselines.json`:
- `baselines/"<name>, h=<h>"/{level,cv_f1,m5/<b>/{f1,f1_lead},vs_FQ_lgbm}`;
- `baselines/"reactive at Q, h=<h>"/delay_ms`;
- `baselines/"fluid, egress - ingress counter, h=<h>"/paired`;
- `reference`.

## 8. Curves on Milestone 5

**Setup.** The frozen LightGBM models, with the threshold swept
(`paper/figs/pr.pdf`, `paper/figs/lead_cdf.pdf`).

**The frozen thresholds were not off.** In every cell and horizon the frozen
point is within 0.01 F1 of the best swept point: FQ (A) 0.877 against 0.881
at h = 10, FA-egress 0.927 against 0.927 at h = 25.

**At 20 ms the ordering holds along the whole curve.** Precision at recall
0.25 / 0.5 / 0.75:

| Cell | 20 ms | 50 ms |
|---|---|---|
| FQ (A) | 0.96 / 0.91 / 0.88 | 0.41 / 0.64 / 0.75 |
| PQ | 0.94 / 0.93 / 0.91 | 0.78 / 0.84 / 0.85 |
| FA-egress | 0.94 / 0.92 / 0.91 | 0.91 / 0.93 / 0.92 |
| FA | 0.66 / 0.62 / 0.58 | 0.70 / 0.65 / 0.62 |

**At 50 ms it holds only at high recall,** where the frozen thresholds sit. At
recall 0.25, FQ falls below FA: 0.41 against 0.70 (Campaign B's FQ, 0.46). FQ's
precision at 50 ms peaks at the frozen point (0.78) and falls for higher
thresholds; why was not investigated.

**Recall at precision ≥ 0.8:**

| Cell | 20 ms | 50 ms |
|---|---|---|
| FQ (A) | 0.95 | never reaches 0.8 |
| FQ (B) | 0.96 | 0.97 |
| PQ | 0.94 | 0.97 |
| FA-egress | 0.98 | 0.99 |
| FA | never reaches 0.8 (highest 0.77) | never reaches 0.8 (highest 0.79) |

**Leads at the frozen thresholds** (onset − the time the first warning is in
hand), median at 20 ms / 50 ms:

| Cell | Median lead (ms) |
|---|---|
| FQ | 12.8 / 15.4 |
| PQ | 13.3 / 17.7 |
| FA-egress | 11.4 / 13.6 |
| FA | 16.2 / 32.5 |

The 10th percentile is 5.3–9.6 ms in the egress-read and lane cells.

**Sentence it supports:** *"At 20 ms, the ordering FQ ≈ PQ ≈ FA-egress > FA
holds along the whole precision–recall curve. At 50 ms it holds in the
high-recall region where the frozen thresholds sit, and those are within 0.01
F1 of the best threshold on fresh seeds. In the queue-reading and
egress-read cells, warnings are in hand a median 11–18 ms before the build-up
starts."*

Sources: `curves.json`:
- `curves/"<A|B> <cell> h=<h>"/{frozen,best_f1_swept,recall_at_precision,lead_ms,lead_ms_p10,points}`;
- `reproduction_exact`.

The precision at fixed recall was read off `points` by linear interpolation in
recall, over swept points with at least 20 alarms, as in the figure.

## 9. Sampling rate

**Setup.** This is the telemetry's sampling rate, not probe overhead: the runs
carried 500 probes/s, and thinning them offline changes nothing the testbed
saw. Every 2nd, 5th or 10th probe was kept, giving 250, 100 and 50 Hz. The
signals were rebuilt from the kept probes, the ground truth stayed at full
rate, and the horizons stayed at 20 and 50 ms. EWMA+slope and Holt
thresholds were re-chosen per rate on the thinned 27 Milestone 4 seeds; no
LightGBM. At 500 Hz the script reproduces the frozen levels and the
registered pooled F1 exactly.

**F1 falls steeply with the rate.**

| Rate | FQ, EWMA+slope (h = 10 / 25) | FQ, Holt (h = 10 / 25) |
|---|---|---|
| 500 Hz | 0.881 / 0.852 | 0.824 / 0.815 |
| 250 Hz | 0.720 / 0.850 | 0.794 / 0.783 |
| 100 Hz | 0.390 / 0.717 | 0.576 / 0.633 |
| 50 Hz | 0.254 / 0.498 | 0.295 / 0.413 |

**What holds at every rate,** for both predictors and both horizons:
- FA − FQ stays below 0: −0.46 to −0.17 at 500 Hz, −0.15 to −0.085 at 50 Hz.
- FA-egress − FA stays above 0: +0.16 to +0.47, then +0.10 to +0.15.
- FA-egress − FQ stays near 0: every interval, t-based and bootstrap, lies
  within [−0.027, +0.048].

**What does not hold.** The lane's effect on the queue reading grows as the
rate falls. PQ − FQ is +0.002 to +0.041 at 500 Hz and −0.023 to +0.025 at
250 Hz. At 100 and 50 Hz it is +0.035 to +0.066, with every interval above 0,
and the intervals reach 0.056–0.092.

At 50 ms between probes, the lane is worth about 0.05 F1 to the queue reading.
Why was not investigated. One untested possibility: during a build-up a FIFO
probe stream leaves the queue more slowly than it entered, so reports thin out
further, and at 20 ms spacing that is no longer small against the horizon.

**Sentence it supports:** *"Thinning the probes from 500 to 50 Hz lowers the
queue reading's F1 from 0.88 to 0.25 at 20 ms. The read-point effects keep
their sign at every rate: the ingress-read counter stays worse than the queue
reading, and the egress-read counter stays equal to it. Below 250 Hz,
however, the priority lane adds 0.035–0.066 F1 to the queue reading, so the
claim that the probe's speed does not matter holds only for dense sampling."*

Sources: `sampling.json`:
- `factors/<f>/{hz,levels,pooled/"<pred> <A|B> <cell> h=<h> <b>",contrasts/"<pred> <A|B> <contrast> h=<h> <b>"}`;
- `reproduction_exact`.

The ranges above are minima and maxima over both predictors and both
horizons at the lower bound.

---

## 11. An independent simulation (added 2026-12-31)

A **simulation**, not a measurement: the reviewer's packet-level model of the
testbed (`paper/analysis/replica_sim.py`), on this repository's traffic
schedules and labelling rule, without BMv2, WSL2, stalls or clock error.

| | Simulated | Recorded |
|---|---|---|
| Build-ups, FIFO A / FIFO B / prio A | 648 / 658 / 646 | 656 / 669 / 650 |
| Fluid model, egress − ingress counter, 20 / 50 ms | +0.37 / +0.18 | +0.39 / +0.20 |

It supports one claim: the platform did not create the build-ups or the
read-point effect. It keeps a lane probe in s1 for 0.1 ms, against 0.7 ms
measured, so its lane ages are not used; nor are its enqueue-depth,
hop-latency, low-rate and two-hop results. Its traffic matches the recorded
schedules of three runs exactly (`paper/tests/test_replica_sim.py`). Sources:
`replica_sim.json`; `baselines.json`: `fluid, egress - ingress counter, h=*`;
`data/m5-result.json`, `data/m5b-result.json`: `pooled/*/lgbm/10/lo/bursts`.

## 12. Which fields are old? (added 2026-12-31)

**Setup.** Plan item 12. FIFO runs only, in-hand clock, thresholds and fits on
the 27 M4 seeds, M5 A and B scored once. Every frozen threshold and registered
score that the script touches is reproduced exactly, including a full LightGBM
refit of FQ at h = 25 (`reproduction_exact`).

**Outcome: hop latency loses clearly**, by the rule fixed in the plan. Pooled F1,
lower bound, campaigns A / B:

| Field | Describes | EWMA+slope, 20 ms | 50 ms | LightGBM, 20 ms | 50 ms |
|---|---|---|---|---|---|
| Dequeue depth | departure | 0.881 / 0.882 | 0.852 / 0.854 | 0.881 / 0.893 | 0.879 / 0.888 |
| Hop latency | arrival | 0.411 / 0.424 | 0.629 / 0.645 | 0.658 / 0.660 | 0.693 / 0.707 |
| Ingress counter | arrival | 0.417 / 0.427 | 0.634 / 0.659 | 0.649 / 0.657 | 0.705 / 0.717 |
| Egress counter | departure | – / 0.903 | – / 0.873 | – / 0.901 | – / 0.927 |

LightGBM is refitted on one field alone for depth and hop latency; the counters
are the frozen FA and FA-egress. Campaign A has no egress counter.

- Hop latency − depth, per seed: −0.22 to −0.47 at 20 ms and −0.17 to −0.22 at
  50 ms, over three predictors and two campaigns. The interval end nearest to 0
  is −0.148. The upper bound gives the same picture.
- Hop latency − ingress counter: −0.013 to +0.009. The two behave alike.
- The simulation expected −0.47 and −0.21 for EWMA+slope; measured −0.465 and
  −0.221 (A), −0.453 and −0.208 (B). LightGBM, which it did not predict, loses
  about half as much at 20 ms (−0.22, −0.24).
- The ground truth in FIFO is built from the dequeue depth, which could favour
  depth. The egress counter is not part of the truth, and hop latency loses as
  much to it: −0.47 / −0.23 (EWMA+slope) and −0.24 / −0.22 (LightGBM), B.

**In false alarms.** False episodes per hour with LightGBM, A / B: 212 / 174 on
depth against 618 / 582 on hop latency at 20 ms, and 508 / 480 against
1214 / 1180 at 50 ms. There are about 1,300 build-ups per hour. Its median lead is
longer (15.6 against 11.4 ms at 20 ms), so it does not lose by warning later.

**What hop latency describes.** For the newest probe in hand at an onset, hop
latency reads 15.6 / 15.2 packets (median, at 750 pkt/s). The backlog was 15 when
that probe entered the queue and 19 when it left. Hop latency was closer to the
first in 89% / 91% of the onsets, with a median error of 0.7 packets against
3.3 / 3.6. This is a check of the assignment. The ages that follow from it (4.0 /
4.1 ms for departure, 25.0 ms for arrival) are not independent evidence.

**The two software corrections tried do not undo the age.** Corrected − ingress counter, per seed, A / B:

| Correction | 20 ms | 50 ms | Share of the gap to the egress counter closed (B) |
|---|---|---|---|
| Fluid model, projected over hΔ + wait | +0.056 / +0.047 | +0.009 / +0.012 | 12%, 6% |
| LightGBM, wait added as a signal | +0.000 / +0.003 | −0.002 / +0.006 | 1%, 3% |

The fluid model's gain is real but small, as the simulation expected (+0.05,
+0.01). LightGBM's intervals all contain 0.

**Depth before an onset.** Median backlog 5, 12.8, 20 and 50 ms before an onset:
19, 17, 16 and 10 packets, in both campaigns, exactly as simulated. A warning
20 ms ahead is given when the queue already holds 16 of the 20 packets.

**Not planned, seen on the way.** LightGBM on depth alone scores above the frozen
FQ model, which also gets hop latency: +0.023 [+0.008, +0.039] (A) and +0.015
[+0.001, +0.029] (B) at 50 ms, +0.005 and +0.010 at 20 ms. Adding the old field
does not help. The lane's small gain does not rest on this: EWMA+slope uses
depth alone and shows it too (+0.027 / +0.037 at 50 ms).

**Limits.** One hop, one traffic model, FIFO only. Enqueue depth was not recorded
and is not tested; the rule predicts that it behaves like hop latency.

**Sentence it supports:** *"Hop latency, a standard INT field that is read at
egress, scores like a counter read at ingress, because both describe the
arrival: it loses 0.17–0.47 F1 to the dequeue depth of the same probes.
Two corrections that use each probe's known wait recover at most 12% of the gap."*

Sources: `field_time.json`: `scores/<field>, <predictor>, h=<h>/<campaign>/<bound>`,
`contrasts`, `share_of_gap_closed`, `onsets`, `frozen_lgbm`, `verdict`. The
unplanned comparison: `scores/depth, lgbm, h=<h>/<campaign>/lo/f1_per_seed` minus
`result/settings/primary/<h>/f1/FQ` of the registered result files.

## Departures from the plan

Each one was decided after the data were seen.

- **Item 1.** The in-hand probe's own reading at the onset (`q`) was added
  after the FA prediction missed, to show why W at the onsets is below Q/μ.
  The planned prediction terms were kept and are reported as planned.
- **Item 2.** The plan did not say which predictor the figure shows. It shows
  EWMA+slope, an alarm series fitted on neither target, so that only the
  scorer changes. LightGBM and Holt are in the JSON.
- **Item 5.** The registered rules were applied to each entry, as a check,
  after P1's interval was seen to move toward its margin.
- **Item 7.** F1 with a required lead of 2 and 5 ms, and the paired fluid
  egress − ingress contrast, were added after the reactive detector's result
  was seen to depend on the bound.
- **Item 8.** The y-axis of the PR figure runs from 0 to 1, so that no swept
  point is cut off. Swept thresholds with fewer than 20 alarms are left out
  of the curves (display only).
- **Items 6 and 9.** LightGBM was not refitted, as planned (estimated over one
  hour). Both use EWMA+slope and Holt.
- **Time.** The estimate was about 7 h for the core and 9.5 h in all. Most of
  it was compute that turned out faster than estimated: the baselines'
  cross-validation takes seconds. Item 6 took 12 minutes and item 9 under 4;
  the rest took a minute or less each.

## Open issues for the text

1. **The upper offset bound can credit the reading that defines an onset.**
   It arrives up to about 2 ms before the onset's grid point (item 7, reactive
   detector: F1 0.75 that falls to 0.24 with a 2 ms lead). The primary lower
   bound is not affected in the same way; the paper should say why the lower
   bound is primary.
2. **P1 is the fragile prediction.** It:
   - passes its margin by 0.0006 (item 3);
   - fails under Bonferroni, though not under Holm (item 4);
   - clears its margin by 0.0002 when lost probes are dropped (item 5);
   - fails in 8 of 28 alternative definitions with the baselines (item 6).

   The claim should not rest on "the lane adds nothing". It should rest on the
   size of the change in PQ − FQ:
   - from +0.3–0.6 to +0.05–0.09 with the same alarms, when only the clock
     changes (item 2);
   - to −0.006 and +0.031 on fresh seeds, with thresholds chosen for the
     in-hand clock (P1).
3. **P5b (FA-egress better than FQ) is fragile;** P5 (not worse) is robust in
   every analysis.
4. **The age model's R term is misspecified** (1.8 ms at the onsets, not 1):
   the onset grid sits after the reading that defines it. Either model it or
   state it.
5. **FQ's precision at 50 ms falls for thresholds above the frozen one**
   (item 8). This was not investigated.
6. **The priority lane helps the queue reading at low sampling rates.** At 100
   and 50 Hz it adds 0.035–0.066 F1, with intervals above 0 (item 9). "Not on
   how fast the probe travels" holds at the testbed's 500 Hz and has to be
   scoped to dense sampling.
