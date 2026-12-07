#!/usr/bin/env python3
# Paper, Phase 1, item 7: the simple baselines (paper/analysis/baselines.py):
# polling, the reactive detector and the fluid model, on hand-made series.
#   .venv/bin/python paper/tests/test_baselines.py
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, '..', 'analysis'))
import baselines as B  # noqa: E402
import common as K  # noqa: E402
from test_age_model import OFF, hops  # noqa: E402

# ---- polling ------------------------------------------------------------------
W = np.array([0, 25, 30, 30, 5, 30, 30, 30, 30, 30], dtype=float)
run = {'sig': {'W': W}, 'n': len(W)}
a = B.poll_alarms(run, 'W', every=3, level=20)
# Polls at samples 0, 3, 6, 9 read 0, 30, 30, 30.
assert list(np.flatnonzero(a)) == [3, 6, 9]
assert list(np.flatnonzero(B.poll_alarms(run, 'W', every=1, level=30))) == [2, 3, 5, 6, 7, 8, 9]

# ---- fluid model ----------------------------------------------------------------
# V + (EWMA(rate) - mu) x h x period: with a constant rate of 450 pkt/s and
# mu = 250, h = 10 samples of 2 ms adds 200 pkt/s x 0.02 s = 4 packets.
V = np.full(50, 6.0)
rate = np.full(50, 450.0)
f, up = B.fluid_forecast(V, rate, h=10, period_ms=2.0)
assert np.allclose(f, 10.0) and up.all()
f, up = B.fluid_forecast(V, np.full(50, 100.0), h=10, period_ms=2.0)
assert np.allclose(f, 6.0 - 3.0) and not up.any()
# The rate is smoothed with the EWMA weight of EWMA+slope (0.2), from its first value.
r = np.array([250.0, 750.0, 750.0])
f, _ = B.fluid_forecast(np.zeros(3), r, h=10, period_ms=2.0)
assert np.allclose(f, [0.0, 0.2 * 500 * 0.02, (0.2 * 750 + 0.8 * 350 - 250) * 0.02])

# ---- reactive detector: delay from the onset to the first report of >= Q in hand ----
n = 400
w = np.zeros(n, dtype=int)
w[100:] = 30
v = K.X.on_hand_clock(dict(K.C.prepare(hops(n, 0, w), n, 2.0, bsent_t0_ns=OFF), seed=1))
# No queueing: probe 100 reads 30, leaves at 200.1 ms (the onset, lower
# bound, collector clock) and is in hand at 203.4 ms: 3.3 ms after the onset.
d = B.reactive_delays(v, 'W', 'lo')
assert len(d) == 1 and np.isclose(d[0], 3.3)
print('ok')
