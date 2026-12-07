# Phase 2, Step 0: does R explain the lane's gain at low sampling rates?

Exploratory; changes no registered verdict. Script `paper/analysis/step0_spacing.py`,
result `paper/results/step0.json`. Milestone 5 Campaign A, thinned as in Phase 1
item 9; lower offset bound unless stated.

**Answer: partly.**

**The mechanism exists.** Consider consecutive reports in hand in the 50 ms
before an onset. In FIFO, the receive gap over the send gap is 1.28, 1.28,
1.20 and 1.20 at 500, 250, 100 and 50 Hz. The term 1 + dW/ds gives 1.30, 1.30,
1.20 and 1.20. In prio the ratio is 1.00.
(`factors/<f>/spacing/<mode>/lo/{ratio_median_of_runs,one_plus_dw_median_of_runs}`)

**R grows with thinning, more in FIFO.** The per-seed median R of the FIFO run
minus that of the prio run is +0.40, +0.79, +1.85 and +2.54 ms at 500, 250, 100
and 50 Hz (`factors/<f>/dR_lo`). At the upper bound it is −0.62, +0.04, +0.88
and +2.11 ms (`dR_hi`). The queue reading's age at the onsets is FQ 4.03 and
PQ 5.30 ms at 500 Hz, and FQ 15.26 and PQ 14.17 ms at 50 Hz
(`factors/<f>/age`). At full rate the queue reading in FIFO is the younger
one; at 50 Hz it is the older one.

**It lines up with the gap only partly.**

*Across seeds.* Spearman's ρ between the per-seed ΔR and the per-seed PQ − FQ
is between −0.28 and +0.21 at 500 and 250 Hz, and between +0.25 and +0.62 at
100 and 50 Hz. At 100 and 50 Hz, 5 of 8 values have p < 0.05
(`factors/<f>/rho`).

*Dose test.* Every prio report is delayed by that rate's mean ΔR (1.85 ms at
100 Hz, 2.54 ms at 50 Hz) and PQ is rescored (`factors/<f>/dose`). At 100 and
50 Hz this removes 24% to 110% of the gap. Six of the eight shares are at least
35%. What is left is −0.003 to +0.038, and 5 of the 8 remaining intervals still
lie above 0.

| Rate | Predictor, h | Gap | Gap with prio delayed | Share removed |
|---|---|---|---|---|
| 100 Hz | EWMA+slope, 10 | +0.052 | +0.024 [+0.006, +0.041] | 54% |
| 100 Hz | EWMA+slope, 25 | +0.035 | −0.003 [−0.024, +0.017] | 110% |
| 100 Hz | Holt, 10 | +0.056 | +0.011 [−0.016, +0.037] | 81% |
| 100 Hz | Holt, 25 | +0.051 | +0.034 [+0.013, +0.054] | 35% |
| 50 Hz | EWMA+slope, 10 | +0.051 | +0.038 [+0.025, +0.052] | 24% |
| 50 Hz | EWMA+slope, 25 | +0.040 | +0.007 [−0.012, +0.026] | 83% |
| 50 Hz | Holt, 10 | +0.066 | +0.030 [+0.008, +0.053] | 54% |
| 50 Hz | Holt, 25 | +0.061 | +0.031 [+0.015, +0.047] | 49% |

At 500 and 250 Hz the gaps are too small for the shares to mean anything.

**Plainly:** the stretched FIFO report spacing explains about half of the
lane's gain at 100 and 50 Hz, not all of it. The dose test is crude: it delays
every prio report by one average amount, where the real ΔR varies by
build-up. The rest of the gain is not explained here.
