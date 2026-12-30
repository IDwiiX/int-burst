#!/usr/bin/env python3
# Paper, item 12: which fields are old (paper/analysis/field_time.py), on
# hand-made series and hop rows.
#   .venv/bin/python paper/tests/test_field_time.py
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, '..', 'analysis'))
import common as K  # noqa: E402
import field_time as T  # noqa: E402
from common import C, CV  # noqa: E402
from test_age_model import OFF, hops  # noqa: E402

# ---- fields ---------------------------------------------------------------------
assert np.allclose(T.packets([0.0, 4.0, 80.0 / 3]), [0, 3, 20])           # ms at 750 pkt/s
rng = np.random.default_rng(1)
sig = {k: rng.uniform(0, 40, 300) for k in ('W', 'delay', 'V', 'rate', 'Ve', 'rate_e')}
run = {'sig': sig, 'n': 300}
b, a = T.with_fields(run, egress=True), T.with_fields(run, egress=False)
assert np.allclose(b['sig']['L'], sig['delay'] * 0.75) and 'Ve' in b['sig']
# Campaign A has no egress counter: using it must fail, not score zeros.
assert 'Ve' not in a['sig'] and 'rate_e' not in a['sig'] and 'Ve' in run['sig']

# On the depth, the trend forecasts are the frozen baselines' own.
holt = {10: {'alpha': 0.5, 'beta': 0.3}}
want = CV.baseline_forecasts([run], 'queue', 10, holt)
got = T.trend_forecasts(sig['W'], 10, holt)
for p in ('ewma_slope', 'holt'):
    assert all(np.array_equal(x, y) for x, y in zip(got[p], want[p][0]))

# ---- fluid model projected over the horizon plus the probe's wait -------------------
V, rate, n = np.full(50, 6.0), np.full(50, 450.0), 50
f, up = T.fluid_corrected(V, rate, np.zeros(n), 10)
assert np.allclose(f, T.B.fluid_forecast(V, rate, 10)[0]) and up.all()      # no wait: the plain model
f, _ = T.fluid_corrected(V, rate, np.full(n, 30.0), 10)
assert np.allclose(f, 6 + 200 * 0.050)                                     # 20 ms ahead + 30 ms old

# ---- LightGBM columns ----------------------------------------------------------------
allq, names = C.features(sig, 'queue')
d, l, w = (T.features(b['sig'], k) for k in ('depth', 'hop latency', 'ingress counter + wait'))
assert d.shape[1] == l.shape[1] == 36 and np.array_equal(d, allq[:, :36])   # FQ's columns without the delay's
assert np.array_equal(l, T.features(dict(b['sig'], W=b['sig']['L']), 'depth'))   # same columns, other field
arr = C.features(sig, 'arrival')[0]
assert w.shape[1] == arr.shape[1] + 35 and np.array_equal(w[:, :arr.shape[1]], arr)
assert np.array_equal(T.features(b['sig'], 'depth + hop latency'), allq)    # the frozen FQ columns

# ---- episodes ------------------------------------------------------------------------
# Alarms at 0, 2 ms (episode 1), 200 ms (2), 400 and 480 ms (3); onset at 500 ms, h = 10 (20 ms).
t = np.arange(0, 600, 2.0)
v = {'n': len(t), 'send_s': t, 'recv_s': np.ones(len(t), bool), 'period_ms': 2.0, 'minutes': 0.01,
     'in_burst_s': {'lo': (t >= 500) & (t < 540)}, 'onsets_ms': {'lo': np.array([500.0])}}
al = np.isin(t, [0, 2, 200, 400, 480, 510])                                # 510 is inside the build-up
assert T.episodes(v, al, 10, 'lo') == (3, 2)
assert T.episodes(v, np.zeros(len(t), bool), 10, 'lo') == (0, 0)
assert T.episodes(v, al, 10, 'lo')[0] == C.alarm_episodes(t[al & ~v['in_burst_s']['lo']], C.EPISODE_GAP_MS)

# ---- what a field describes, and the depth before an onset ----------------------------
# The queue grows by one packet per probe from probe 100 on; a probe that finds D
# packets waits D / 750 s. Hop latency then matches the queue found, not the one left.
n = 400
own_qt = np.zeros(n, dtype=np.int64)
q = np.zeros(n, dtype=int)
q[100:160] = np.arange(60)
q[160:] = 60
g = hops(n, 0, q)
g['qtime_us'] = 0
s = T.at_onsets(g)
tr = K.C.truth(g, 'fifo')
assert len(tr['onsets_us']) == 1
# No queueing in these rows: ingress is 100 us before egress, so the backlog at
# ingress is the previous probe's reading, one packet less than the probe's own.
assert s['lo']['at_egress'][0] - s['lo']['at_ingress'][0] == 1 and s['lo']['latency'][0] == 0
g['qtime_us'] = np.round(np.maximum(q - 1, 0) / 750 * 1e6).astype(int)     # latency = the queue found
s = T.at_onsets(g)
assert abs(s['lo']['latency'][0] - s['lo']['at_ingress'][0]) < 0.01
dep = T.depth_before(tr, (2, 4, 10, 1e6))
on = int(np.searchsorted(tr['grid_us'], tr['onsets_us'][0]))
assert dep[2] == [tr['W'][on - 1]] and dep[10] == [tr['W'][on - 5]] and dep[1e6] == []

# ---- how the outcome is read (ANALYSIS_PLAN.md, item 12) ---------------------------------
iv = lambda m, half=0.02: {'mean': m, 'boot': [m - half, m + half], 't': [m - half, m + half]}
assert T.verdict([iv(-0.4), iv(-0.2)]) == 'loses clearly'
assert T.verdict([iv(-0.4), iv(-0.06)]) == 'mixed'                          # the interval reaches -0.04
assert T.verdict([iv(-0.4), iv(-0.04)]) == 'incomplete'
assert np.isclose(T.closed(0.5, 0.6, 0.9), 0.25)                            # (corrected - ingress) / (egress - ingress)
print('ok')
