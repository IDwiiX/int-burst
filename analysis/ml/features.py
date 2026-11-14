#!/usr/bin/env python3
# Milestone 3 feature table: one row per probe sample t, built from samples
# <= t of the same run only (tests/test_ml_features.py). Labels, stalls and the
# series come from analyze.py; nothing is normalised here.
#   .venv/bin/python analysis/ml/features.py data/ds002        # prints a summary
#
# Columns (100):
#   s1/s2 qdepth (packets) and qtime (ms) at lags 0..19; the first samples of a
#     run are padded with its first value
#   EWMA of s1 qdepth at alpha 0.1, 0.2, 0.5 (same recursion as ewma_alarms) and
#     its one-step slope
#   least-squares slope of s1 qdepth over the last 5, 10, 20 samples
#   rolling mean, std, max of s1 qdepth over 10 and 50 samples
#   gap_ms: arrival gap of the probe at h2; the nominal period on missing probes
#   missing_10/50: missing probes among the last 10/50 samples
#   stall: flag_stalls() restricted to received probes. analyze.py also flags the
#     missing probes inside a stalled gap, which is only known once the next
#     probe arrives, so those are left at 0 here.
#   since_Q: samples since s1 qdepth was last >= Q (0 while it is), capped at
#     SINCE_CAP so it cannot encode the position in the run
# Time is the probe send index, as in analyze.py: a sample counts as known at
# its own index. The telemetry lag is handled in the scoring (telemetry_lag.py).
import json
import os
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from analyze import flag_stalls, load_run, load_series  # noqa: E402

Q, K, MERGE, STALL_MS = 20, 5, 50, 4.0
HORIZONS = (5, 10, 25)
LAGS = 20
ALPHAS = (0.1, 0.2, 0.5)
SLOPE_W = (5, 10, 20)
ROLL_W = (10, 50)
MISS_W = (10, 50)
SINCE_CAP = 1000
RAW = ('s1_qdepth', 's1_qtime', 's2_qdepth', 's2_qtime')

FEATURE_NAMES = (
    ['%s_lag%d' % (c, j) for c in RAW for j in range(LAGS)]
    + [n for a in ALPHAS for n in ('ewma_a%g' % a, 'ewma_a%g_slope' % a)]
    + ['slope_%d' % w for w in SLOPE_W]
    + ['roll_%s_%d' % (f, w) for w in ROLL_W for f in ('mean', 'std', 'max')]
    + ['gap_ms'] + ['missing_%d' % w for w in MISS_W] + ['stall', 'since_Q'])


def _lagged(x, lags):
    pad = np.concatenate((np.full(lags - 1, x[0]), x))
    return [pad[lags - 1 - j:len(pad) - j] for j in range(lags)]


def _slope(x, w):
    """Least-squares slope over samples t-w+1..t, per sample."""
    k = np.arange(w) - (w - 1) / 2.0
    k /= np.sum(k * k)
    pad = np.concatenate((np.full(w - 1, x[0]), x))
    return np.convolve(pad, k[::-1], mode='valid')


def make_features(q1, qt1, q2, qt2, ktime_ns, filled, period_ms, Q=Q, stall_ms=STALL_MS):
    """Feature matrix (n, len(FEATURE_NAMES)), float32. q*: qdepth per sample,
    qt*: qtime in ms, ktime_ns/filled as in analyze.load_series."""
    q1 = np.asarray(q1, dtype=float)
    filled = np.asarray(filled, dtype=bool)
    n = len(q1)
    cols = []
    for x in (q1, qt1, q2, qt2):
        cols += _lagged(np.asarray(x, dtype=float), LAGS)
    s = pd.Series(q1)
    for a in ALPHAS:
        e = s.ewm(alpha=a, adjust=False).mean().to_numpy()
        cols += [e, np.diff(e, prepend=e[0])]
    cols += [_slope(q1, w) for w in SLOPE_W]
    for w in ROLL_W:
        r = s.rolling(w, min_periods=1)
        cols += [r.mean().to_numpy(), r.std(ddof=0).to_numpy(), r.max().to_numpy()]
    gap, stall = flag_stalls(ktime_ns, filled, period_ms, stall_ms)
    cols.append(np.where(np.isnan(gap), period_ms, gap))
    f = pd.Series(filled.astype(float))
    cols += [f.rolling(w, min_periods=1).sum().to_numpy() for w in MISS_W]
    cols.append((stall & ~filled).astype(float))
    t = np.arange(n)
    last = np.maximum.accumulate(np.where(q1 >= Q, t, -1))
    cols.append(np.where(last >= 0, np.minimum(t - last, SINCE_CAP), SINCE_CAP))
    return np.column_stack(cols).astype(np.float32)


def horizon_target(onsets, n, h):
    """y[t] = True if a burst onset falls in (t, t+h]."""
    y = np.zeros(n, dtype=bool)
    for o in onsets:
        y[max(0, o - h):o] = True
    return y


def load(prefix):
    """One run -> dict: X (all samples), q, qt (s1 qtime in samples), in_burst,
    onsets, stall (analyze.py's flag, for scoring), period_ms."""
    a = SimpleNamespace(hop=0, Q=Q, k=K, merge=MERGE, period_ms=None, stall_ms=STALL_MS)
    run = load_run(prefix + '.csv', a)
    s1 = run['series']
    s2, _ = load_series(run['df'], 1)
    s2 = s2.reindex(s1.index).ffill().bfill()
    X = make_features(run['q'], s1['qtime_us'].to_numpy() / 1000.0,
                      s2['qdepth'].to_numpy(), s2['qtime_us'].to_numpy() / 1000.0,
                      s1['ktime_ns'].to_numpy(), s1['filled'].to_numpy(), run['period_ms'])
    return {'name': prefix, 'X': X, 'q': run['q'],
            'qt': s1['qtime_us'].to_numpy() / (1000.0 * run['period_ms']),
            'in_burst': run['in_burst'], 'onsets': run['onsets'], 'stall': run['stall'],
            'period_ms': run['period_ms']}


def load_part(part, split='data/split.json'):
    """All runs of one part ('train' or 'test') of the split."""
    with open(split) as f:
        return [load(p) for p in json.load(f)[part]]


def stack(runs):
    """Out-of-burst rows of all runs: X, run index per row, {h: target}."""
    keep = [~r['in_burst'] for r in runs]
    X = np.concatenate([r['X'][k] for r, k in zip(runs, keep)])
    g = np.concatenate([np.full(int(k.sum()), i) for i, k in enumerate(keep)])
    y = {h: np.concatenate([horizon_target(r['onsets'], len(r['q']), h)[k]
                            for r, k in zip(runs, keep)]) for h in HORIZONS}
    return X, g, y


def unstack(runs, s):
    """Pooled out-of-burst scores back to one array per run, NaN inside bursts."""
    out, i = [], 0
    for r in runs:
        k = ~r['in_burst']
        a = np.full(len(k), np.nan)
        a[k] = s[i:i + int(k.sum())]
        i += int(k.sum())
        out.append(a)
    assert i == len(s)
    return out


if __name__ == '__main__':
    for p in sys.argv[1:]:
        r = load(p)
        out = ~r['in_burst']
        print('%s: %d samples, %d features, %d bursts, %.1f%% in burst' % (
            p, len(r['q']), r['X'].shape[1], len(r['onsets']), 100 * r['in_burst'].mean()))
        for h in HORIZONS:
            y = horizon_target(r['onsets'], len(r['q']), h)
            print('  h=%d: %d positive rows of %d outside bursts (%.2f%%)' % (
                h, int(y[out].sum()), int(out.sum()), 100 * y[out].mean()))
