#!/usr/bin/env python3
# Paper, Phase 1, item 5: features and alarms with lost probes dropped instead
# of carried forward (paper/analysis/missing.py), on a hand-made run.
#   .venv/bin/python paper/tests/test_missing.py
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, '..', 'analysis'))
import common as K  # noqa: E402
import missing as MS  # noqa: E402
from test_age_model import OFF, hops  # noqa: E402

n = 400
w = (np.arange(n) % 37).astype(int)                 # a sawtooth: every sample differs from its neighbours
g = hops(n, 0, w)
full = K.C.prepare(g, n, 2.0, bsent_t0_ns=OFF)
lost = K.C.prepare(g.drop(index=[150]).reset_index(drop=True), n, 2.0, bsent_t0_ns=OFF)
assert not lost['recv_s'][150] and lost['recv_s'].sum() == n - 1

names = K.C.feature_names('queue')
lag1, lag2 = names.index('W_lag1'), names.index('W_lag2')
Xc = K.C.features(lost['sig'], 'queue')[0]          # carried forward (registered)
Xd = MS.features_dropped(lost, 'queue')              # dropped: one row per received sample
assert Xd.shape == (n - 1, Xc.shape[1])
# Sample 151, the first after the gap: carried forward, its lag 1 is the filled
# sample 150 (= sample 149's value) and its lag 2 sample 149 again; dropped,
# lag 1 is sample 149 and lag 2 sample 148.
i = 150                                              # row of sample 151 among the received samples
assert Xc[151, lag1] == w[149] and Xc[151, lag2] == w[149]
assert Xd[i, lag1] == w[149] and Xd[i, lag2] == w[148]
# Before the gap the two agree.
assert np.array_equal(Xd[:150], Xc[:150])

# Baseline alarms: a lost sample never alarms; without a loss nothing changes.
holt = {10: {'alpha': 0.5, 'beta': 0.3}}
for pred in ('ewma_slope', 'holt'):
    a = MS.alarms_dropped(lost, 'queue', 10, pred, 20.0, holt)
    assert a.shape == (n,) and not a[150]
    assert np.array_equal(MS.alarms_dropped(full, 'queue', 10, pred, 20.0, holt),
                          K.F.alarms(full, 'queue', 10, pred, 20.0, holt))
# Loss summary: how many probes were lost and how many of them in a burst. The
# sawtooth is >= 20 for 34 ms in every 74 ms; the 40 ms gaps are merged (< 100
# ms), so one burst runs from sample 20 to the end and holds sample 150.
s = MS.loss(lost)
assert full['bursts'] == 1 and s['sent'] == n and s['lost'] == 1 and s['lost_in_burst'] == 1
assert MS.loss(full)['lost'] == 0
print('ok')
