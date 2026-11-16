#!/usr/bin/env python3
# The exploratory Milestone 4 analyses (analysis/m4/explore_inhand.py): the age
# of the newest reading in hand at an onset, and the view of a run on the
# in-hand clock that the registered scorer is run on. Hand-made hop rows.
#   .venv/bin/python tests/test_m4_explore.py
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'analysis', 'm4'))
import cells as C  # noqa: E402
import explore_inhand as X  # noqa: E402

START, OFF = 1_000_000, 10**12


def hops(n, flags, own_q, ld_q=None, own_qt_us=None, path_ms=3.0):
    """s1 hop rows, probes sent every 2 ms, 0.3 ms to the switch; a probe leaves
    s1 0.1 ms + its queueing delay after it enters and reaches the sink path_ms later."""
    k = np.arange(n)
    qt = np.zeros(n, dtype=np.int64) if own_qt_us is None else np.asarray(own_qt_us, dtype=np.int64)
    ingress = START + 2000 * k
    egress = ingress + 100 + qt
    return pd.DataFrame({
        'probe_seq': k, 'flags': flags, 'qdepth': own_q, 'qtime_us': qt, 'egress_ts_us': egress,
        'ingress_ts_us': ingress, 'arr_cnt': np.zeros(n, dtype=np.int64),
        'last_data_qdepth': np.zeros(n, dtype=int) if ld_q is None else ld_q,
        'last_data_qtime_us': np.zeros(n, dtype=int), 'last_data_ts_us': egress - 50,
        'send_ns': 1000 * (ingress - 300) + OFF, 'ktime_ns': 1000 * egress + int(path_ms * 1e6) + OFF})


n = 400
w = np.zeros(n, dtype=int)
w[100:] = 30                 # the backlog stays: probes never overtake each other

# ---- information age, fifo --------------------------------------------------
# Probes 100.. wait 40 ms, so probe 100 leaves s1 (and the backlog reads 30) at
# START + 240.1 ms: the onset. It is in hand 3 ms later. The newest probe in
# hand before the onset is probe 99, which left s1 at START + 198.1 ms and
# entered it at START + 198.0 ms.
g = hops(n, 0, w, own_qt_us=np.where(w > 0, 40_000, 0))
a = X.info_age(g)
assert a['mode'] == 'fifo' and a['bursts'] == 1
assert np.allclose(a['queue']['lo'], [42.0]) and np.allclose(a['arrival']['lo'], [42.1]), a
assert np.allclose(a['queue']['hi'], [42.0])               # probe 100 is in hand exactly at the onset: not before

# ---- information age, prio --------------------------------------------------
# The data's backlog is written 0.05 ms before each probe leaves. It reads 30
# from probe 100 on (written at START + 200.05 ms); on the 2 ms grid the onset
# is START + 200.1 ms. At the lower offset bound (true offset - 0.3 ms) the
# onset is at 199.8 ms on the collector's clock: probe 98 (in hand at 199.1)
# is the newest; its backlog reading is from 196.05 and its ingress from 196.0.
g = hops(n, 1, np.zeros(n, dtype=int), ld_q=w)
a = X.info_age(g)
assert a['mode'] == 'prio' and np.allclose(a['queue']['lo'], [4.05]) and np.allclose(a['arrival']['lo'], [4.1]), a
# At the upper bound (true offset + 3 ms) the onset is 3.3 ms later: probe 99.
assert np.allclose(a['queue']['hi'], [2.05]) and np.allclose(a['arrival']['hi'], [2.1]), a
# An onset before any probe is in hand has no age.
early = np.zeros(n, dtype=int)
early[0:60] = 30
a = X.info_age(hops(n, 1, np.zeros(n, dtype=int), ld_q=early))
assert a['bursts'] == 1 and len(a['queue']['lo']) == 0 and a['no_probe_in_hand']['lo'] == 1

# ---- the run on the in-hand clock -------------------------------------------
r = C.prepare(hops(n, 0, w, own_qt_us=np.where(w > 0, 40_000, 0)), n, 2.0, bsent_t0_ns=OFF)
v = X.on_hand_clock(r)
ok = r['recv_s']
assert np.allclose(v['send_s'][ok], (r['send_s'] + r['lag_s'])[ok]) and np.all(v['lag_s'][ok] == 0)
assert v['sig'] is r['sig'] and np.array_equal(v['onsets_ms']['lo'], r['onsets_ms']['lo'])
onset = r['onsets_ms']['lo'][0]                             # about 240.1 ms after the first send
# Probes 100.. are sent from 200 ms on: the first ones before the onset, all in hand after it.
assert not r['in_burst_s']['lo'][100:119].any() and v['in_burst_s']['lo'][100:150].all()
assert not v['in_burst_s']['lo'][:100].any()

alarm = np.zeros(n, dtype=bool)
alarm[95:111] = True
# Registered scorer, h = 25 (50 ms): 16 alarms sent before the onset; those sent
# within 50 ms of it are 96..110; only 96..99 are in hand before it.
c = C.score(r, alarm, 25, 'lo')
assert (c['alarms'], c['tp_alarms'], c['alarms_in_time'][0], c['bursts_in_time'][0]) == (16, 15, 4, 1), c
# In-hand clock: 100..110 are in hand during the burst and dropped. 95..99 are
# in hand 46.7 to 38.7 ms before the onset: all inside the 50 ms window.
c = C.score(v, alarm, 25, 'lo')
assert (c['alarms'], c['tp_alarms'], c['alarms_in_time'][0], c['predicted']) == (5, 5, 5, 1), c
assert np.allclose(c['lead_after_lag'], [onset - (r['send_s'][95] + r['lag_s'][95])]) and c['lead'] == c['lead_after_lag']
# h = 10 (20 ms): nothing is in hand in the last 20 ms before the onset.
c = C.score(v, alarm, 10, 'lo')
assert (c['alarms'], c['tp_alarms'], c['predicted']) == (5, 0, 0), c
# The target on the in-hand clock: an onset within h after the report is in hand.
y = C.target(v, 25, 'lo')
hand = r['send_s'] + r['lag_s']
assert np.array_equal(np.flatnonzero(y), np.flatnonzero(ok & (hand < onset) & (onset - hand <= 50.0)))
assert y[99] and not y[100] and C.target(r, 25, 'lo')[100]           # the registered target counts probe 100

# ---- pooled summary of ages -------------------------------------------------
s = X.quantiles([1.0, 2.0, 3.0, 4.0, 100.0])
assert s['n'] == 5 and s['median'] == 3.0 and abs(s['p90'] - 61.6) < 1e-9
assert X.quantiles([]) == {'n': 0, 'median': None, 'p90': None}

# ---- paired contrasts: settings a predictor does not have are skipped -------
per = lambda v: {b: {'f1_per_seed': {str(k): v + 0.01 * k for k in range(6)}} for b in C.BOUNDS}
level = {'FQ': 0.5, 'FA': 0.4, 'PQ': 0.8, 'PA': 0.9}
res = {c: {p: {str(h): dict({'frozen': None if (c[0] == 'F' and h == 10) else per(level[c]), 'rechosen': per(level[c])},
                            **({'retargeted': per(level[c])} if p == 'lgbm' else {}))
               for h in X.HORIZONS} for p in X.CV.PREDICTORS} for c in level}
rows = X.contrasts(res)
pick = lambda **k: [r for r in rows if all(r[a] == v for a, v in k.items())]
assert not pick(h=10, setting='frozen') and not pick(predictor='holt', setting='retargeted')
assert len(pick(h=25, setting='frozen')) == 3 * 2 * 5 and len(pick(setting='retargeted')) == 2 * 2 * 5
r = pick(h=25, predictor='lgbm', setting='rechosen', bound='lo', what='PQ - FQ')[0]
assert abs(r['mean'] - 0.3) < 1e-9 and r['n'] == 6
r = pick(h=10, predictor='holt', setting='rechosen', bound='hi', what='(PA - PQ) - (FA - FQ)')[0]
assert abs(r['mean'] - 0.2) < 1e-9
r = pick(h=25, predictor='ewma_slope', setting='frozen', bound='lo', what='FA - FQ')[0]
assert abs(r['mean'] + 0.1) < 1e-9 and pick(h=25, predictor='holt', setting='frozen', bound='lo', what='PA - PQ')[0]['mean'] > 0.09
print('ok')
