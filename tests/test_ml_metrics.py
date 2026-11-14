#!/usr/bin/env python3
# Milestone 3 evaluation wrapper: same numbers as analyze.score, plus lag,
# stall-free scoring and the alarm threshold search.
#   .venv/bin/python tests/test_ml_metrics.py
import os
import sys

import numpy as np

HERE = os.path.dirname(__file__)
sys.path.insert(0, os.path.join(HERE, '..', 'analysis'))
sys.path.insert(0, os.path.join(HERE, '..', 'analysis', 'ml'))
from analyze import label_bursts, score  # noqa: E402
from metrics import choose_threshold, evaluate, sample_pr_auc  # noqa: E402

#            0  1  2  3  4  5  6  7  8  9 10 11 12 13 14 15
q = np.array([0, 0, 2, 5, 9, 9, 9, 0, 0, 9, 0, 3, 6, 9, 9, 9])
in_burst, onsets, _ = label_bursts(q, Q=9, k=3)          # onsets 4, 13
stall = np.zeros(len(q), dtype=bool)
stall[12] = True                                         # just before the second onset
run = {'q': q, 'qt': np.zeros(len(q)), 'in_burst': in_burst, 'onsets': onsets,
       'stall': stall, 'period_ms': 2.0}

# Same case as tests/test_analyze.py: alarms 3, 9, 11, 12 outside bursts, h = 2.
alarm = q >= 3
ref = score(alarm, in_burst, onsets, 2, 2.0)
e = evaluate([run], [alarm], h=2)
for key in ('alarms', 'tp_alarms', 'bursts', 'bursts_predicted', 'precision', 'recall', 'f1'):
    assert e[key] == ref[key], (key, e[key], ref[key])
assert e['lead_mean_samples'] == 1.5 and e['lead_median_samples'] == 1.5, e
# 16 samples of 2 ms = 32 ms; 4 alarms.
assert abs(e['alarms_per_min'] - 4 / (0.032 / 60)) < 1e-6, e
# qtime 0: every first alarm is in time, with the full index lead.
assert e['in_time_share_predicted'] == 1.0 and e['in_time_share_bursts'] == 1.0, e
assert e['lead_after_lag_median'] == 1.5, e
# Two runs pool by counts.
e2 = evaluate([run, run], [alarm, np.zeros(len(q), dtype=bool)], h=2)
assert e2['alarms'] == 4 and e2['bursts'] == 4 and e2['recall'] == 0.5, e2

# A lag of 1.5 samples on every probe: onset 4 (first alarm 3, lead 1) is now
# late, onset 13 (first alarm 11, lead 2) still has 0.5 samples.
run_lag = dict(run, qt=np.full(len(q), 1.5))
e = evaluate([run_lag], [alarm], h=2)
assert e['in_time_share_predicted'] == 0.5 and e['in_time_share_bursts'] == 0.5, e
assert e['by_required_lead'][0]['recall'] == 0.5 and e['by_required_lead'][2]['recall'] == 0.0, e
# Alarms 3 (-0.5), 11 (0.5), 12 (-0.5): one of four alarms is in time.
assert e['by_required_lead'][0]['precision'] == 0.25, e

# Stall-free: onset 13 has a stall in [11, 13), so it and the alarms in its
# window (11, 12) drop out. Left: alarms 3 (TP) and 9 (FP), one burst.
e = evaluate([run], [alarm], h=2, stall_free=True)
assert (e['alarms'], e['tp_alarms'], e['bursts'], e['bursts_predicted']) == (2, 1, 1, 1), e

# Threshold search: scores equal to q. Thresholds 3 and 5 give F1 0.857 and
# 0.8 (see above and below); 6 gives alarms 9, 12 -> P 0.5, R 0.5. 3 wins.
scores = q.astype(float)
thr, f1, _ = choose_threshold([run], [scores], h=2, candidates=[3, 5, 6, 7])
assert thr == 3 and abs(f1 - 2 * 0.75 / 1.75) < 1e-9, (thr, f1)
# In-burst samples carry no score and are never alarms.
masked = np.where(in_burst, np.nan, scores)
assert choose_threshold([run], [masked], h=2, candidates=[3, 5, 6, 7])[0] == 3
# Sample PR-AUC outside bursts: the target at h = 2 is {2, 3, 11, 12}; ranking
# by q puts 9 (q=9) first, then 12, 3, 11, 2.
ap = sample_pr_auc([run], [scores], h=2)
assert abs(ap - (1 / 2 + 2 / 3 + 3 / 4 + 4 / 5) / 4) < 1e-9, ap
print('ok')
