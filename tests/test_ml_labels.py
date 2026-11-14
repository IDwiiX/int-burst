#!/usr/bin/env python3
# Milestone 3 targets agree with the scorer in analyze.py.
#   .venv/bin/python tests/test_ml_labels.py
import os
import sys

import numpy as np

HERE = os.path.dirname(__file__)
sys.path.insert(0, os.path.join(HERE, '..', 'analysis'))
sys.path.insert(0, os.path.join(HERE, '..', 'analysis', 'ml'))
from analyze import label_bursts, score  # noqa: E402
from features import horizon_target  # noqa: E402

#            0  1  2  3  4  5  6  7  8  9 10 11 12 13 14 15
q = np.array([0, 0, 2, 5, 9, 9, 9, 0, 0, 9, 0, 3, 6, 9, 9, 9])
in_burst, onsets, _ = label_bursts(q, Q=9, k=3)
assert list(onsets) == [4, 13]
# h = 2: an onset in (t, t+2] -> t in {2, 3} and {11, 12}.
assert list(np.flatnonzero(horizon_target(onsets, len(q), 2))) == [2, 3, 11, 12]
assert list(np.flatnonzero(horizon_target(onsets, len(q), 5))) == [0, 1, 2, 3, 8, 9, 10, 11, 12]
assert not horizon_target(np.array([], dtype=int), 5, 3).any()

# Sample by sample against the scorer: a single alarm at t (outside bursts) is
# a true positive exactly when the target at t is 1.
rng = np.random.default_rng(1)
q = rng.integers(0, 25, 3000)                # noise with short runs above Q
for s in rng.choice(np.arange(100, 2900, 40), 25, replace=False):
    q[s:s + rng.integers(5, 30)] = 30        # bursts, some close enough to merge
in_burst, onsets, _ = label_bursts(q, Q=20, k=5, merge=50)
assert 10 < len(onsets) < 25, len(onsets)
for h in (5, 10, 25):
    y = horizon_target(onsets, len(q), h)
    for t in np.flatnonzero(~in_burst):
        alarm = np.zeros(len(q), dtype=bool)
        alarm[t] = True
        assert score(alarm, in_burst, onsets, h, 1.0)['tp_alarms'] == int(y[t]), (h, t)
    # Alarming on the target itself: every alarm is right, every burst that has
    # an out-of-burst sample in its window is predicted with the full lead.
    r = score(y, in_burst, onsets, h, 1.0)
    assert r['alarms'] == int((y & ~in_burst).sum()) and r['precision'] == 1.0, r
    assert r['recall'] == 1.0, r
print('ok')
