#!/usr/bin/env python3
# Paper, Phase 2, Step 0: R at the onsets of thinned probe streams and the
# departure spacing of FIFO probes (paper/analysis/step0_spacing.py), on
# hand-made runs.
#   .venv/bin/python paper/tests/test_step0.py
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, '..', 'analysis'))
import age_model as A  # noqa: E402
import common as K  # noqa: E402
import step0_spacing as Z  # noqa: E402
from test_age_model import OFF, hops  # noqa: E402

n = 600
w = np.zeros(n, dtype=int)
w[200:] = 30
g = hops(n, 0, w)          # no queueing: in hand 3.4 ms after sending, egress 0.1 ms after ingress

# ---- R at the onsets, all probes kept: what the age model measures -------------
r1 = Z.at_onsets(g, 1)
b = A.per_burst(g)
for bound in K.C.BOUNDS:
    assert np.allclose(r1[bound]['R'], b[bound]['R']) and np.allclose(r1[bound]['age_egress'], b[bound]['age_egress'])
# Onset at START + 400.1 ms on s1's clock; lower bound: 399.8 ms on the
# collector clock (from START). Probe k is in hand at 2k + 3.1 ms: probe 198 at
# 399.1, so R = 0.7 ms.
assert np.allclose(r1['lo']['R'], [0.7])
# Every 5th probe: probe 195 is the newest kept one in hand (393.1): R = 6.7 ms.
r5 = Z.at_onsets(g, 5)
assert np.allclose(r5['lo']['R'], [6.7]) and np.allclose(r5['lo']['age_egress'], [6.7 + 3.3])
# Every 10th: probe 190 (383.1): R = 16.7 ms.
assert np.allclose(Z.at_onsets(g, 10)['lo']['R'], [16.7])

# ---- departure spacing: receive gap over send gap = 1 + dW/ds --------------------
# Probes 150..199 wait 1 ms more each (W rises by 1 ms every 2 ms sent: dW/ds =
# 0.5); they leave, and reach the collector, 3 ms apart.
qt = np.zeros(n, dtype=np.int64)
qt[150:200] = 1000 * np.arange(50)
qt[200:] = 1000 * 49
g2 = hops(n, 0, w, own_qt_us=qt)
sp = Z.spacing(g2, window_ms=50.0)
# The 50 ms before the onset hold the rising probes: ratio 1.5, as 1 + dW/ds.
assert np.isclose(sp['lo']['ratio_median'], 1.5) and np.isclose(sp['lo']['one_plus_dw_median'], 1.5)
# Without a change in W the ratio is 1.
assert np.isclose(Z.spacing(g, window_ms=50.0)['lo']['ratio_median'], 1.0)

# ---- the dose test: delaying every report of a run ------------------------------
v = K.X.on_hand_clock(dict(K.C.prepare(g, n, 2.0, bsent_t0_ns=OFF), seed=1))
d = Z.delayed(v, 5.0)
ok = v['recv_s']
assert np.allclose(d['send_s'][ok], v['send_s'][ok] + 5.0) and np.all(d['lag_s'][ok] == 0)
# Probe 198 was in hand before the onset; 5 ms later it is not, and it now
# counts as sent inside the build-up.
assert not v['in_burst_s']['lo'][198] and d['in_burst_s']['lo'][198]
print('ok')
