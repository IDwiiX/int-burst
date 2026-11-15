#!/usr/bin/env python3
# Hand-checked case for the burst labeller and scorer.
#   .venv/bin/python tests/test_analyze.py
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'analysis'))
from analyze import (ewma_alarms, flag_stalls, holt, holt_alarms, label_bursts,  # noqa: E402
                     pool, score, stall_before, sweep_h)

#            0  1  2  3  4  5  6  7  8  9 10 11 12 13 14 15
q = np.array([0, 0, 2, 5, 9, 9, 9, 0, 0, 9, 0, 3, 6, 9, 9, 9])
in_burst, onsets, ends = label_bursts(q, Q=9, k=3)
assert list(onsets) == [4, 13], onsets      # sample 9 is a 1-sample run, too short
assert list(ends) == [7, 16], ends

alarm = q >= 3                              # threshold baseline, thr = 3
r = score(alarm, in_burst, onsets, h=2, dt_ms=1.0)
# alarms outside bursts: 3, 9, 11, 12. TP if an onset is in (t, t+2]:
# 3 -> 4 yes, 9 -> no, 11 -> 13 yes, 12 -> 13 yes.
assert r['alarms'] == 4 and r['tp_alarms'] == 3, r
# onset 4: alarms in [2,3] -> first is 3, lead 1. onset 13: [11,12] -> 11, lead 2.
assert r['bursts_predicted'] == 2 and r['mean_lead_samples'] == 1.5, r
assert abs(r['f1'] - 2 * 0.75 / 1.75) < 1e-9, r
# merge: bursts [4,7) and [13,16) are 6 samples apart.
_, onsets, ends = label_bursts(q, Q=9, k=3, merge=6)
assert list(onsets) == [4, 13] and list(ends) == [7, 16], (onsets, ends)
in_burst, onsets, ends = label_bursts(q, Q=9, k=3, merge=7)
assert list(onsets) == [4] and list(ends) == [16], (onsets, ends)
assert in_burst[4:16].all() and not in_burst[:4].any(), in_burst
# three bursts, only the first two close: [0,3) [4,7) [20,23)
q2 = np.array([9, 9, 9, 0, 9, 9, 9] + [0] * 13 + [9, 9, 9])
_, onsets, ends = label_bursts(q2, Q=9, k=3, merge=2)
assert list(onsets) == [0, 20] and list(ends) == [7, 23], (onsets, ends)

# Level + trend (Holt's linear method) against EWMA+slope on a steady ramp of
# 2 per sample. An EWMA with alpha = 0.2 settles (1 - alpha) / alpha = 4 samples
# behind the ramp; Holt's level settles on it and its trend on the slope.
ramp = 2.0 * np.arange(200)
level, trend = holt(ramp, alpha=0.5, beta=0.3)
assert abs(level[-1] - ramp[-1]) < 1e-6 and abs(trend[-1] - 2.0) < 1e-6, (level[-1], trend[-1])
# Alarm when the h-step forecast reaches Q = 301, h = 10: 2t + 20 >= 301 from
# t = 141 for Holt; the EWMA forecast is 8 lower, so 4 samples later.
first = lambda a: int(np.flatnonzero(a)[0])
assert first(holt_alarms(ramp, 301, 10, 0.5, 0.3)) == 141
assert first(ewma_alarms(ramp, 301, 10, 0.2)) == 145
# Flat or falling series never alarm (trend must be positive), and the first
# sample starts at level = q[0], trend = 0.
assert not holt_alarms(np.full(50, 30.0), 20, 10, 0.5, 0.3).any()
assert not holt_alarms(100.0 - np.arange(50), 20, 10, 0.5, 0.3).any()
level, trend = holt(np.array([4.0, 6.0]), alpha=0.5, beta=0.5)
assert (level[0], trend[0]) == (4.0, 0.0) and (level[1], trend[1]) == (5.0, 0.5), (level, trend)

# Stalls: the arrival gap between consecutive *received* probes at h2 exceeds the
# expected spacing, (missing seqs + 1) * period, by >= 4 ms. Seqs 5, 6 are
# missing (filled; load_series forward-fills their ktime from seq 4).
# 1 ms period (M1): same as the old "gap >= 5 ms" whenever nothing is lost.
#            seq: 0  1  2  3   4   5   6   7   8
ms = np.array([0, 1, 2, 9, 10, 10, 10, 18, 23])
filled = np.array([0, 0, 0, 0, 0, 1, 1, 0, 0], dtype=bool)
gap, stall = flag_stalls(ms * 1_000_000, filled, period_ms=1.0, thr_ms=4.0)
assert np.isnan(gap[0]) and np.isnan(gap[5]) and np.isnan(gap[6]), gap
assert list(gap[[1, 2, 3, 4, 7, 8]]) == [1, 1, 7, 1, 8, 5], gap    # raw gaps
# 2 -> 3: 7 ms vs 1 expected, seq 3 ends it. 4 -> 7: 8 ms vs 3 expected: seqs 5, 6
# (missing) and 7. 7 -> 8: 5 ms vs 1 expected = exactly 4 ms extra, which counts.
assert list(np.flatnonzero(stall)) == [3, 5, 6, 7, 8], stall
# 2 ms period: two tail-dropped probes leave a 6.5 ms gap, only 0.5 ms more than
# the 6 ms expected, so no stall (the old 5 ms rule flagged it). A 7 ms gap with
# nothing lost is 5 ms extra: a stall.
#             seq: 0  1  2  3  4    5     6
ms2 = np.array([0, 2, 2, 2, 8.5, 10.5, 17.5])
filled2 = np.array([0, 0, 1, 1, 0, 0, 0], dtype=bool)
_, stall2 = flag_stalls(ms2 * 1_000_000, filled2, period_ms=2.0, thr_ms=4.0)
assert list(np.flatnonzero(stall2)) == [6], stall2
# A stall in [onset-h, onset) marks the burst.
assert list(stall_before(np.array([2, 4, 9]), stall, h=2)) == [False, True, True]

# Pooling sums the counts; the pooled lead is the mean over all predicted bursts.
r1 = {'alarms': 4, 'tp_alarms': 3, 'bursts': 2, 'bursts_predicted': 2, 'mean_lead_ms': 1.5}
r2 = {'alarms': 6, 'tp_alarms': 1, 'bursts': 3, 'bursts_predicted': 1, 'mean_lead_ms': 6.0}
p = pool([r1, r2])
assert (p['alarms'], p['tp_alarms'], p['bursts'], p['bursts_predicted']) == (10, 4, 5, 3), p
assert p['precision'] == 0.4 and p['recall'] == 0.6 and abs(p['f1'] - 0.48) < 1e-12, p
assert p['mean_lead_ms'] == 3.0, p                       # (1.5*2 + 6*1) / 3
assert pool([{'alarms': 0, 'tp_alarms': 0, 'bursts': 0, 'bursts_predicted': 0,
              'mean_lead_ms': None}])['precision'] is None

# The sweep on the hand-checked series above reproduces score() at h = 2 samples.
in_burst, onsets, _ = label_bursts(q, Q=9, k=3)
run = {'q': q, 'in_burst': in_burst, 'onsets': onsets, 'period_ms': 1.0,
       'stall': np.zeros(len(q), dtype=bool)}
rows = sweep_h([run], [2], Q=9, thr=3, alpha=0.2)
t = [r for r in rows if r['baseline'] == 'threshold'][0]
assert t['h_samples'] == 2 and t['h_ms'] == 2.0, t     # h is in samples; ms = h * period
assert t['precision'] == 0.75 and t['recall'] == 1.0 and t['mean_lead_ms'] == 1.5, t
assert t['bursts_stall_before'] == 0 and t['recall_no_stall'] == 1.0, t
# At a 2 ms period the same h in samples gives the same counts, ms values doubled.
t_2 = [r for r in sweep_h([dict(run, period_ms=2.0)], [2], Q=9, thr=3, alpha=0.2)
       if r['baseline'] == 'threshold'][0]
assert t_2['h_ms'] == 4.0 and t_2['mean_lead_ms'] == 3.0 and t_2['precision'] == 0.75, t_2
# Runs with different probe periods have no single h in ms.
t_mix = sweep_h([run, dict(run, period_ms=2.0)], [2], Q=9, thr=3, alpha=0.2)[0]
assert t_mix['h_ms'] is None, t_mix
# Two copies of the run pool to the same rates with doubled counts.
rows2 = sweep_h([run, run], [2], Q=9, thr=3, alpha=0.2)
t2 = [r for r in rows2 if r['baseline'] == 'threshold'][0]
assert t2['alarms'] == 2 * t['alarms'] and t2['precision'] == t['precision'], t2
# A stall just before onset 13 removes that burst from the no-stall recall.
run_s = dict(run, stall=np.zeros(len(q), dtype=bool))
run_s['stall'][12] = True
t3 = [r for r in sweep_h([run_s], [2], Q=9, thr=3, alpha=0.2) if r['baseline'] == 'threshold'][0]
assert t3['bursts_stall_before'] == 1 and t3['recall_no_stall'] == 1.0, t3
print('ok')
