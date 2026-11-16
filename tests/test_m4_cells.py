#!/usr/bin/env python3
# Milestone 4 cells (analysis/m4/cells.py): signals, features, targets and the
# scoring in ms, on hand-made hop rows.
#   .venv/bin/python tests/test_m4_cells.py
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'analysis', 'm4'))
import cells as C  # noqa: E402
from truth import U32  # noqa: E402

# ---- virtual backlog: V <- clip(V + arrivals - 250 pkt/s x dt, 0, 64) --------
# Probes 2 ms apart drain 0.5 packets each. Arrivals 0, 3, 3, 0, 0, 0, 0, 0, 0.
ing = 1000 + 2000 * np.arange(10)
arr = np.cumsum([7, 0, 3, 3, 0, 0, 0, 0, 0, 0])
V, rate = C.virtual_backlog(arr, ing)
assert np.allclose(V, [0, 0, 2.5, 5, 4.5, 4, 3.5, 3, 2.5, 2]), V
assert np.allclose(rate, [0, 0, 1500, 1500, 0, 0, 0, 0, 0, 0]), rate
# A long gap between two received probes (4 lost): one update over 10 ms.
V, rate = C.virtual_backlog([0, 10, 10], [0, 10000, 12000])
assert np.allclose(V, [0, 7.5, 7.0]) and np.allclose(rate, [0, 1000, 0])
# Capped at the queue's depth, and the counter may wrap.
V, _ = C.virtual_backlog([U32 - 50, 150], [0, 2000])
assert V[1] == 64.0
# Two probes with the same ingress stamp: dt is taken as 0.1 ms, not 0.
V, rate = C.virtual_backlog([0, 1], [5000, 5000])
assert np.isfinite(rate).all() and rate[1] == 10000.0

# ---- missing probes hold the previous value ---------------------------------
assert list(C.fill([5.0, 6.0, 9.0], [1, 2, 5], 7)) == [5, 5, 6, 6, 6, 9, 9]


def hops(n, flags, own_q, drop=(), ld_q=None, own_qt_us=None, ld_qt_us=None, data_per_probe=None,
         path_ms=3.0, start_us=1_000_000, offset_ns=10**12, to_switch_us=300):
    """Hop rows of s1 for probes sent every 2 ms. The probe leaves s1 its own
    queueing delay after it enters and reaches the sink path_ms later."""
    k = np.arange(n)
    own_qt = np.zeros(n, dtype=np.int64) if own_qt_us is None else np.asarray(own_qt_us, dtype=np.int64)
    ingress = start_us + 2000 * k
    egress = ingress + 100 + own_qt
    arr = np.cumsum(np.zeros(n, dtype=np.int64) if data_per_probe is None else data_per_probe)
    df = pd.DataFrame({
        'probe_seq': k, 'flags': flags, 'qdepth': own_q, 'qtime_us': own_qt,
        'egress_ts_us': egress % U32, 'ingress_ts_us': ingress % U32, 'arr_cnt': arr % U32,
        'last_data_qdepth': np.zeros(n, dtype=int) if ld_q is None else ld_q,
        'last_data_qtime_us': np.zeros(n, dtype=int) if ld_qt_us is None else ld_qt_us,
        'last_data_ts_us': (egress - 50) % U32,
        'send_ns': 1000 * (ingress - to_switch_us) + offset_ns,
        'ktime_ns': 1000 * egress + int(path_ms * 1e6) + offset_ns})
    return df.drop(index=list(drop)).reset_index(drop=True)


# ---- one fifo run: depth 30 for samples 100..149, probes 120..123 lost ------
n = 400
w = np.zeros(n, dtype=int)
w[100:150] = 30
qt = np.where(w > 0, 40_000, 0)                       # a probe in the burst waits 40 ms
r = C.prepare(hops(n, 0, w, drop=range(120, 124), own_qt_us=qt), n, 2.0, bsent_t0_ns=10**12)
assert r['mode'] == 'fifo' and r['n'] == n and r['bursts'] == 1
assert int(r['recv_s'].sum()) == n - 4 and not r['recv_s'][120:124].any()
assert r['sig']['W'][119] == 30 and (r['sig']['W'][120:124] == 30).all()      # held
assert np.isnan(r['send_s'][121]) and np.allclose(r['send_s'][[0, 1, 399]], [0, 2, 798])
assert abs(r['lag_s'][0] - 3.4) < 1e-6 and abs(r['lag_s'][110] - 43.4) < 1e-6
# Offset bounds: the true offset is 1e12 ns; the fastest probe took 0.3 ms to
# s1 and 3 ms from it, so lo = true - 0.3 ms and hi = true + 3 ms. The first
# probe with depth 30 leaves s1 at its ingress + 40.1 ms.
on_true = 2.0 * 100 + 0.3 + 40.1
assert np.allclose(r['onsets_ms']['lo'], [on_true - 0.3], atol=2.0), r['onsets_ms']
assert np.allclose(r['onsets_ms']['hi'] - r['onsets_ms']['lo'], 3.3)
# Probes sent inside the burst, as placed with each bound; lost ones never.
for b in C.BOUNDS:
    inside = np.flatnonzero(r['in_burst_s'][b])
    assert r['send_s'][inside].min() >= r['onsets_ms'][b][0]
    assert r['send_s'][inside].max() < r['ends_ms'][b][0] and not r['in_burst_s'][b][120:124].any()
assert r['in_burst_s']['lo'].sum() > 0 and not r['in_burst_s']['lo'][:100].any()

# ---- the same in prio: the data queue's depth comes from the register -------
p = C.prepare(hops(n, 1, np.zeros(n, dtype=int), ld_q=w, ld_qt_us=np.where(w > 0, 120_000, 0)), n, 2.0,
              bsent_t0_ns=10**12)
assert p['mode'] == 'prio' and p['bursts'] == 1 and p['sig']['W'][110] == 30
assert p['sig']['delay'][110] == 120.0 and r['sig']['delay'][110] == 40.0     # ms
assert abs(p['lag_s'][110] - 3.4) < 1e-6                                       # probes do not wait

# ---- FA-egress: the arrival counter at the probe's egress -------------------
# Readings (ingress time, counter): (0, 0), (2000, 4), (4000, 8), (6000, 8).
# Interpolated at the egress times and rounded; held after the last reading.
ce = C.egress_counter([0, 4, 8, 8], [0, 2000, 4000, 6000], [1000, 2400, 4000, 9000])
assert list(ce) == [2, 5, 8, 8], ce
# The changed program reports the arrivals since the ingress reading itself.
assert list(C.egress_counter([0, 4, 8, 8], [0, 2000, 4000, 6000], [1000, 2400, 4000, 9000],
                             arr_since=[3, 1, 0, 2])) == [3, 5, 8, 10]
# The counter may wrap, and two probes may share an ingress stamp (the later
# reading stands).
assert list(C.egress_counter([U32 - 2, 2, 6], [0, 2000, 4000], [2000, 4000, 4000])) == [4, 8, 8]
assert list(C.egress_counter([0, 3, 9], [0, 2000, 2000], [2000, 2100, 2200])) == [9, 9, 9]
# One fifo run: 2 data packets per probe gap from sample 100 to 149, and the
# probes from 100 on wait 20 ms (10 probe gaps). At ingress, probe 100 has seen
# 2 of those packets; when it leaves, 20 more have arrived.
dp = np.where((np.arange(n) >= 100) & (np.arange(n) < 150), 2, 0)
ge = hops(n, 0, np.zeros(n, dtype=int), own_qt_us=np.where(np.arange(n) >= 100, 20_000, 0), data_per_probe=dp)
e = C.prepare(ge, n, 2.0)
assert e['sig']['V'][100] == 1.5 and e['sig']['V'][99] == 0                    # 2 arrivals - 0.5 drained
assert e['sig']['Ve'][99] == 0 and 15 <= e['sig']['Ve'][100] <= 17, e['sig']['Ve'][98:102]
assert e['sig']['rate_e'][99] == 0 and e['sig']['rate_e'][101] == 1000.0       # 2 packets per 2 ms
# With the field of the changed program the counter is read, not interpolated.
ge2 = ge.assign(arr_since=np.where(np.arange(n) == 100, 40, 0))
e2 = C.prepare(ge2, n, 2.0)
assert e2['sig']['Ve'][100] > 30 and np.array_equal(e2['sig']['V'], e['sig']['V'])
assert np.array_equal(C.prepare(ge2, n, 2.0, egress_from='interp')['sig']['Ve'], e['sig']['Ve'])
assert np.array_equal(C.prepare(ge, n, 2.0, egress_from='interp')['sig']['Ve'], e['sig']['Ve'])
try:
    C.prepare(ge, n, 2.0, egress_from='read')
    raise AssertionError('reading a field the file does not have must fail')
except ValueError:
    pass
# Features of the egress side: the same columns as the arrival side, on Ve and rate_e.
Xe, names_e = C.features(e['sig'], 'egress')
assert names_e == [x.replace('rate_', 'rate_e_').replace('V_', 'Ve_') for x in C.feature_names('arrival')]
assert C.feature_names('egress') == names_e and Xe.shape == (n, len(names_e))

# ---- target: an onset within (send, send + h samples] -----------------------
on = r['onsets_ms']['lo'][0]
y = C.target(r, 10)
first = int(np.ceil((on - 20.0) / 2.0))               # first probe sent within 20 ms of the onset
last = int(np.ceil(on / 2.0)) - 1                     # last probe sent before it
assert list(np.flatnonzero(y)) == [k for k in range(first, last + 1) if r['recv_s'][k]]
assert not C.target(r, 10)[120:124].any() and C.target(r, 25).sum() > y.sum()

# ---- scoring in ms: an alarm must be in hand before the onset ---------------
k = np.arange(n)
# fifo: probes from sample 100 on wait 40 ms in the queue; depth 30 from sample
# 120 to 170. Probe 120 leaves s1 280.1 ms after sample 0 entered it, 280.4 ms
# after sample 0 was sent: the onset is at 280.1 ms with the lower offset bound
# and at 283.4 with the upper one. Probes sent from then on are inside the burst.
wf = np.where((k >= 120) & (k <= 170), 30, 0)
rf = C.prepare(hops(n, 0, wf, drop=[137], own_qt_us=np.where(k >= 100, 40_000, 0)), n, 2.0)
assert np.allclose(rf['onsets_ms']['lo'], [280.1]) and np.allclose(rf['onsets_ms']['hi'], [283.4])
alarm = np.zeros(n, dtype=bool)
alarm[[50, 135, 137, 138, 145]] = True                # 137 was lost, 145 is inside the burst
# 135 and 138 are sent 10.1 and 4.1 ms before the onset, within h = 10 samples,
# but their reports take 43.4 ms: true positives by send time, not in time.
c = C.score(rf, alarm, 10, 'lo')
assert c['alarms'] == 3 and c['bursts'] == 1 and c['predicted'] == 1 and c['tp_alarms'] == 2, c
assert c['bursts_in_time'][0] == 0 and c['alarms_in_time'][0] == 0
assert np.allclose(c['lead'], [10.1]) and np.allclose(c['lead_after_lag'], [10.1 - 43.4])
assert c['episodes'] == 2 and c['minutes'] == n * 2.0 / 60000.0     # 50 alone; 135 and 138 together
assert C.score(rf, alarm, 2, 'lo')['predicted'] == 0                # 4.1 ms is more than 2 samples
# prio: the register shows depth 30 from sample 120 on and the probes do not
# wait. Onset at 240.1 ms (lower bound) or 243.4 (upper). Alarms at 115 and 118
# are sent 10.1 and 4.1 ms before it and are in hand 3.4 ms later: in time.
pq = C.prepare(hops(n, 1, np.zeros(n, dtype=int), ld_q=np.where(k >= 120, 30, 0)), n, 2.0)
assert np.allclose(pq['onsets_ms']['lo'], [240.1]) and np.allclose(pq['onsets_ms']['hi'], [243.4])
alarm = np.zeros(n, dtype=bool)
alarm[[50, 115, 118, 121]] = True
c = C.score(pq, alarm, 10, 'lo')                      # 121 is sent at 242 ms: inside the burst
assert c['alarms'] == 3 and c['bursts_in_time'][0] == 1 and c['alarms_in_time'][0] == 2, c
assert np.allclose(c['lead_after_lag'], [10.1 - 3.4])
rep = C.report([c])
assert rep['in_time_share'] == 1.0 and abs(rep['alarms_per_min'] - 3 / c['minutes']) < 1e-9
assert rep['episodes'] == 2 and abs(rep['lag_precision'] - 2 / 3) < 1e-9 and rep['lag_recall'] == 1.0
assert abs(C.lag_f1([c]) - rep['lag_f1']) < 1e-12 and C.lag_f1([]) == -1.0
# At the upper bound the deadline is 3.3 ms later: 121 is now sent before the
# burst, 1.4 ms ahead, too late to be in hand; the first alarm gains 3.3 ms.
c = C.score(pq, alarm, 10, 'hi')
assert c['alarms'] == 4 and c['alarms_in_time'][0] == 2 and np.allclose(c['lead_after_lag'], [10.0])

# ---- the ceiling: bursts some probe could have warned of in time ------------
# fifo: every probe sent in the last 20 ms before the onset waits 40 ms, so no
# predictor can be in time at h = 10; at h = 25 the probes sent 50 to 44 ms
# before the onset are in hand in time. prio: the probes take 3.4 ms.
assert C.warnable(rf, 10, 'lo') == (0, 1) and C.warnable(rf, 25, 'lo') == (1, 1)
assert C.warnable(pq, 10, 'lo') == (1, 1) and C.warnable(pq, 1, 'lo') == (0, 1)     # 2 ms < 3.4 ms

for side, level, other, cols in (('queue', 'W', 'delay', 71), ('arrival', 'V', 'rate', 71), ('rate', 'rate', None, 35)):
    names = C.feature_names(side)
    assert len(names) == cols == len(set(names)), (side, len(names))
    allowed = (level + '_', other + '_') if other else (level + '_',)
    assert all(nm.startswith(allowed) for nm in names), side
    rng = np.random.default_rng(0)
    sig = {key: rng.uniform(0, 60, 300) for key in ('W', 'delay', 'V', 'rate')}
    X, _ = C.features(sig, side)
    assert X.shape == (300, cols) and X.dtype == np.float32
    changed = {key: np.concatenate((v[:200], v[200:] + 7.0)) for key, v in sig.items()}
    X2, _ = C.features(changed, side)
    assert np.array_equal(X[:200], X2[:200]) and not np.array_equal(X[200:], X2[200:])
    # The other side's signals are not read at all.
    for key in set(sig) - {level, other}:
        swapped = dict(sig, **{key: sig[key] + 1.0})
        assert np.array_equal(X, C.features(swapped, side)[0]), (side, key)
Xq, nq = C.features({'W': np.array([0, 25, 25, 3, 3.0]), 'delay': np.zeros(5), 'V': np.zeros(5),
                     'rate': np.zeros(5)}, 'queue')
assert list(Xq[:, nq.index('W_since_Q')]) == [C.SINCE_CAP, 0, 0, 1, 2]
assert list(Xq[:, nq.index('W_lag1')]) == [0, 0, 25, 25, 3]

# ---- baselines: forecast h samples ahead and "rising" -----------------------
x = np.array([0, 0, 2, 4, 6, 8, 8, 8, 2.0])
f, up = C.ewma_forecast(x, 10, 0.2)
e = pd.Series(x).ewm(alpha=0.2, adjust=False).mean().to_numpy()
assert np.allclose(f, e + 10 * np.diff(e, prepend=e[0])) and list(up) == [0, 0, 1, 1, 1, 1, 1, 1, 0]
f, up = C.holt_forecast(x, 5, 0.5, 0.3)
assert f[5] > x[5] and up[5] and len(f) == len(x)

# ---- onsets of a seed's two runs, matched across transports -----------------
shift, pairs = C.onset_shift({'onsets_bg_ms': np.array([100.0, 500.0, 900.0])},
                             {'onsets_bg_ms': np.array([103.0, 530.0, 898.0, 1200.0])})
assert list(shift) == [3.0, -2.0] and pairs == [(0, 0), (2, 2)]
print('ok')
