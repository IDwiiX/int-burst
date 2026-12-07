#!/usr/bin/env python3
# Paper, Phase 1, item 2: the same alarms scored with the send-time anchor and
# on the in-hand clock (paper/analysis/anchor.py), on a hand-made FIFO run.
#   .venv/bin/python paper/tests/test_anchor.py
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, '..', 'analysis'))
import anchor as AN  # noqa: E402
import common as K  # noqa: E402
from test_age_model import OFF, hops  # noqa: E402  (its asserts run once on import)

n = 400
w = np.zeros(n, dtype=int)
w[100:] = 30
w[90:100] = 19
qt = np.where(w == 30, 40_000, np.where(w == 19, 25_000, 0))
run = dict(K.C.prepare(hops(n, 0, w, own_qt_us=qt), n, 2.0, bsent_t0_ns=OFF), seed=1)
# Run time: probe k is sent at 2k ms. The onset is at 240.1 ms (lower bound).
# Probe 98 is sent at 196 ms, waits 25.1 ms and is in hand at 224.4 ms.
assert np.isclose(run['onsets_ms']['lo'][0], 240.1)
alarm = np.zeros(n, dtype=bool)
alarm[98] = True

c = AN.curves([run], [alarm], (10, 25))
send, hand = {x['h']: x for x in c['send']}, {x['h']: x for x in c['hand']}
# Send-time anchor: the window counts from 196 ms, 44.1 ms before the onset:
# outside 20 ms (h = 10), inside 50 ms (h = 25), and the report is in hand in time.
assert send[10]['f1'] == 0.0 and send[25]['f1'] == 1.0 and send[25]['in_time_share'] == 1.0
# In-hand clock: in hand 15.7 ms before the onset, inside both windows.
assert hand[10]['f1'] == 1.0 and hand[25]['f1'] == 1.0 and hand[10]['in_time_share'] == 1.0
# Ceiling at h = 10: probes 111..120 are sent in the window and all wait 40 ms
# (none in time); on the in-hand clock probes 96..99 are in hand in the window.
assert send[10]['ceiling'] == 0.0 and hand[10]['ceiling'] == 1.0 and send[25]['ceiling'] == 1.0
# Per seed F1 is kept for the contrasts.
assert send[10]['f1_per_seed'] == {'1': 0.0} and hand[10]['f1_per_seed'] == {'1': 1.0}
print('ok')
