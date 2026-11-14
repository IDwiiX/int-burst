#!/usr/bin/env python3
# Milestone 3 features are causal: the row at t uses samples <= t only.
#   .venv/bin/python tests/test_ml_features.py
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'analysis', 'ml'))
from features import FEATURE_NAMES, SINCE_CAP, make_features  # noqa: E402

PERIOD = 2.0


def series(rng, n):
    """Random two-hop series with missing probes and a few long arrival gaps."""
    filled = rng.random(n) < 0.05
    filled[0] = False
    dt = np.full(n, PERIOD) + rng.normal(0, 0.05, n)
    dt[rng.random(n) < 0.03] += 9.0                      # stalls
    kt = np.cumsum(dt) * 1e6
    for i in np.flatnonzero(filled):                     # load_series forward-fills
        kt[i] = kt[i - 1]
    return {'q1': rng.integers(0, 40, n).astype(float), 'qt1': rng.random(n) * 30,
            'q2': rng.integers(0, 5, n).astype(float), 'qt2': rng.random(n),
            'ktime_ns': kt.astype(np.int64), 'filled': filled}


def feats(s):
    return make_features(s['q1'], s['qt1'], s['q2'], s['qt2'], s['ktime_ns'], s['filled'],
                         period_ms=PERIOD, Q=20)


rng = np.random.default_rng(0)
n = 400
a = series(rng, n)
Fa = feats(a)
assert Fa.shape == (n, len(FEATURE_NAMES)), Fa.shape
assert len(set(FEATURE_NAMES)) == len(FEATURE_NAMES)
assert np.isfinite(Fa).all()

# Replace everything after t0 (values, arrival times, which probes are missing):
# rows 0..t0 must not move.
b = series(rng, n)
for t0 in (0, 1, 7, 19, 20, 49, 50, 123, 398):
    mix = {k: np.concatenate((a[k][:t0 + 1], b[k][t0 + 1:])) for k in a}
    # Keep arrival times increasing across the cut.
    mix['ktime_ns'][t0 + 1:] += a['ktime_ns'][t0] - b['ktime_ns'][t0] + 10 ** 9
    Fm = feats(mix)
    assert np.array_equal(Fa[:t0 + 1], Fm[:t0 + 1]), 'future leaks into t <= %d: %s' % (
        t0, [FEATURE_NAMES[j] for j in np.flatnonzero((Fa[:t0 + 1] != Fm[:t0 + 1]).any(axis=0))])
    assert not np.array_equal(Fa, Fm)                    # the change is visible later

# Hand-checked values on a short series (no missing probes, regular arrivals).
q = np.array([0, 2, 4, 6, 30, 30, 1, 0], dtype=float)
z = np.zeros(len(q))
kt = (np.arange(len(q)) * PERIOD * 1e6).astype(np.int64)
kt[5:] += 7_000_000                                      # probe 5 arrives 7 ms late
F = make_features(q, q * 10, z, z, kt, z.astype(bool), period_ms=PERIOD, Q=20)
col = lambda name: F[:, FEATURE_NAMES.index(name)]
assert list(col('s1_qdepth_lag0')) == list(q)
assert list(col('s1_qdepth_lag2')) == [0, 0, 0, 2, 4, 6, 30, 30]     # padded with q[0]
assert list(col('s1_qtime_lag1')) == [0, 0, 20, 40, 60, 300, 300, 10]
assert np.allclose(col('ewma_a0.5'), [0, 1, 2.5, 4.25, 17.125, 23.5625, 12.28125, 6.140625])
assert np.allclose(col('ewma_a0.5_slope')[:4], [0, 1, 1.5, 1.75])
assert np.allclose(col('slope_5')[:4], [0, 0.4, 1.0, 1.6])           # LSQ over 5, padded
assert np.allclose(col('slope_5')[3], np.polyfit(np.arange(5), [0, 0, 2, 4, 6], 1)[0])
assert np.allclose(col('roll_mean_10')[:5], [0, 1, 2, 3, 8.4])
assert np.allclose(col('roll_max_10'), [0, 2, 4, 6, 30, 30, 30, 30])
assert np.allclose(col('roll_std_10')[:3], [0, 1, np.std([0, 2, 4])])
assert np.allclose(col('gap_ms'), [2, 2, 2, 2, 2, 9, 2, 2])
assert list(col('stall')) == [0, 0, 0, 0, 0, 1, 0, 0]
assert list(col('missing_10')) == [0] * 8
# Depth first reaches Q at sample 4; before that the counter sits at its cap.
assert list(col('since_Q')) == [SINCE_CAP] * 4 + [0, 0, 1, 2]

# A missing probe: counted in missing_*, and neither it nor the gap around it
# is a stall (flag_stalls marks the filled sample only once the next probe is in).
filled = np.array([0, 0, 1, 0, 0], dtype=bool)
kt = np.array([0, 2, 2, 12, 14]) * 1_000_000             # 10 ms over 2 periods: +6 ms
F = make_features(np.ones(5), z[:5], z[:5], z[:5], kt, filled, period_ms=PERIOD, Q=20)
col = lambda name: F[:, FEATURE_NAMES.index(name)]
assert list(col('missing_10')) == [0, 0, 1, 1, 1]
assert list(col('stall')) == [0, 0, 0, 1, 0]
assert np.allclose(col('gap_ms'), [2, 2, 2, 10, 2])
print('ok')
