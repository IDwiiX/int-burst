#!/usr/bin/env python3
# Hand-checked case for the burst labeller and scorer.
#   .venv/bin/python tests/test_analyze.py
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'analysis'))
from analyze import label_bursts, score  # noqa: E402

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
print('ok')
