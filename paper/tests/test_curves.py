#!/usr/bin/env python3
# Paper, Phase 1, item 8: precision-recall sweep and lead times
# (paper/analysis/curves.py), on a hand-made run.
#   .venv/bin/python paper/tests/test_curves.py
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, '..', 'analysis'))
import common as K  # noqa: E402
import curves as CU  # noqa: E402
from test_age_model import OFF, hops  # noqa: E402

n = 400
w = np.zeros(n, dtype=int)
w[100:] = 30
v = K.X.on_hand_clock(dict(K.C.prepare(hops(n, 0, w), n, 2.0, bsent_t0_ns=OFF), seed=1))
# Probes leave at once (no queueing here) and are in hand 3.4 ms after they
# are sent; the onset is at 200.1 ms (lower bound). Score = sample index below
# 300, so a threshold t alarms on samples t..299; samples in hand inside the
# burst do not count. (The burst ends 1.3 ms before the last probe is in hand:
# without the cap that probe would alarm after it.)
s = np.where(np.arange(n) < 300, np.arange(n), -np.inf).astype(float)
on = v['onsets_ms']['lo'][0]
pts = CU.sweep([v], [s], 10, thresholds=[85.0, 95.0, 99.0], bound='lo')
by = {p['threshold']: p for p in pts}
# Threshold 95: samples 95.. alarm; outside the burst only those in hand
# before the onset count, all within 20 ms of it: precision 1, recall 1.
assert by[95.0]['precision'] == 1.0 and by[95.0]['recall'] == 1.0
# Threshold 85: samples 85..98 are in hand before the onset (173.4 to 199.4
# ms); 85..88 more than 20 ms before it, so they are false alarms: 10 of 14.
p85 = by[85.0]
assert p85['alarms'] == 14 and abs(p85['precision'] - 10 / 14) < 1e-12 and p85['recall'] == 1.0
# The read-off: the largest recall among swept points with at least this precision.
assert CU.recall_at_precision(pts, 0.99) == 1.0
assert CU.recall_at_precision([{'precision': 0.5, 'recall': 0.9}, {'precision': 0.95, 'recall': 0.4}], 0.9) == 0.4
assert CU.recall_at_precision([{'precision': 0.5, 'recall': 0.9}], 0.9) is None
# Lead times at one threshold: onset - time in hand of the first alarm in the window.
leads = CU.leads([v], [s >= 95.0], 10, 'lo')
assert len(leads) == 1 and 0 < leads[0] <= 20.0
# Thresholds from alarm shares among received samples outside bursts.
t = CU.candidates([v], [s], shares=(0.5,))
assert len(t) == 1 and 0 < t[0] < n
print('ok')
