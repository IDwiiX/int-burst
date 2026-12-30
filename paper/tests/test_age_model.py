#!/usr/bin/env python3
# Paper, Phase 1, item 1: the age model (paper/analysis/age_model.py) on
# hand-made hop rows (the builder of tests/test_m4_explore.py).
#   .venv/bin/python paper/tests/test_age_model.py
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'analysis'))
import age_model as A  # noqa: E402
import common as K  # noqa: E402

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
w[100:] = 30
w[90:100] = 19                                   # ten probes leave just below Q
qt = np.where(w == 30, 40_000, np.where(w == 19, 25_000, 0))
# Probes 90..99 wait 25 ms and 100.. wait 40 ms: no probe overtakes another
# (probe 99 leaves at 223.1 ms, probe 100 at 240.1 ms after START).
g = hops(n, 0, w, own_qt_us=qt)
X = K.X.info_age(g)

# ---- per burst: the newest probe in hand before the onset, decomposed ---------
# Onset at START + 240.1 ms (probe 100 leaves, reading 30). Offsets: lo is the
# true offset - 0.3 ms, hi the true offset + 3 ms. At lo the onset is at
# 239.8 ms on the collector clock; probe 99 is in hand at 226.1 ms: R = 13.7,
# d = 3.3 (3 ms path + 0.3 ms of the bound), W = 25.1.
b = A.per_burst(g)
assert b['mode'] == 'fifo' and b['bursts'] == 1
lo = b['lo']
assert np.allclose(lo['R'], [13.7]) and np.allclose(lo['d'], [3.3]) and np.allclose(lo['W'], [25.1]), lo
# Identities: an egress reading is R + d old at the onset, an ingress reading R + d + W.
assert np.allclose(lo['age_egress'], lo['R'] + lo['d']) and np.allclose(lo['age_ingress'], lo['R'] + lo['d'] + lo['W'])
# They are the ages explore_inhand.info_age measures.
for bound in K.C.BOUNDS:
    assert np.allclose(b[bound]['age_queue'], X['queue'][bound]) and np.allclose(b[bound]['age_ingress'], X['arrival'][bound])
assert np.allclose(b['hi']['d'], [0.0]) and np.allclose(b['hi']['R'], [17.0])
assert list(lo['q']) == [19]                     # probe 99 read 19 packets

# ---- per probe: the path delay, the stay at s1, sender to s1 ------------------
p = A.per_probe(g)
assert np.allclose(p['lo']['d'], 3.3) and np.allclose(p['hi']['d'], 0.0)
assert np.allclose(p['lo']['a'], 0.0) and np.allclose(p['hi']['a'], 3.3)
assert np.allclose(p['W'][:90], 0.1) and np.allclose(p['W'][90:100], 25.1) and np.allclose(p['W'][100:], 40.1)
# The lag the send-time anchor charges is a + W + d, at either bound.
for bound in K.C.BOUNDS:
    assert np.allclose(p['L'], p[bound]['a'] + p['W'] + p[bound]['d'])

# ---- the prediction: sums of a-priori terms -----------------------------------
pr = A.predict({'d': 2.0, 'W_closed': 26.0, 'W_emp': 20.0, 'W_prio': 0.1})
assert pr['FQ'] == 3.0 and pr['FA-egress'] == 3.0 and pr['FA (Q/mu)'] == 29.0 and pr['FA (near Q)'] == 23.0
assert pr['PQ'] == 5.0 and abs(pr['PA'] - 3.1) < 1e-12
# The second wait prediction, W = D / lambda (plan, item 10), is kept beside Q / mu.
assert 'FA (D/lambda)' not in pr
pr = A.predict({'d': 2.0, 'W_closed': 26.0, 'W_emp': 20.0, 'W_prio': None, 'W_rate': 21.5})
assert pr['FA (D/lambda)'] == 24.5 and pr['FA (Q/mu)'] == 29.0
# lambda per burst: the packets the probe left behind (19) over its wait (25.1 ms).
rate = A.arrival_rate([b])
assert rate['lo']['n'] == 1 and np.isclose(rate['lo']['median'], 19 / 0.0251)
# On the onsets it is estimated from, D / lambda gives back the wait: an identity,
# which is why main() estimates lambda on other seeds than it predicts.
assert np.isclose(A.wait_from_rate(rate['lo']['median']), 25.1) and A.D_HAT == K.C.Q - 1
# The near-Q wait is the median stay of probes whose own reading is Q - 1.
assert np.isclose(A.near_q_wait([g]), 25.1)

# ---- the send-time anchor -----------------------------------------------------
# h* = (a + W + d) / period: the horizon from which a probe can be in hand in
# time when the window is counted from its send time.
assert A.h_star(0.5, 26.0, 2.5) == 14.5
# Probe k is sent at 2k - 0.3 ms (collector clock, from START). Lower bound,
# onset at 239.8 ms. h = 10: the window [219.8, 239.8) holds probes 111..120,
# all waited 40.1 ms (L = 43.4): none is in hand before the onset.
win = A.window(g, 10)
assert win['lo']['probes'] == 10 and win['lo']['bursts_in_time'] == 0 and win['lo']['bursts'] == 1
assert np.isclose(win['lo']['L_median'], 43.4) and np.isclose(win['lo']['d_median'], 3.3)
# h = 25: [189.8, 239.8) holds probes 96..120; 96..99 waited 25.1 ms (L = 28.4)
# and are in hand from 220.1 to 226.1 ms, before the onset.
win = A.window(g, 25)
assert win['lo']['probes'] == 25 and win['lo']['bursts_in_time'] == 1
assert np.isclose(win['lo']['L_median'], 43.4)
print('ok')
