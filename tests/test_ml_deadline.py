#!/usr/bin/env python3
# The Milestone 3 deadline check (analysis/ml/deadline_check.py): the clock
# offset bounds of a v1 recording and the in-time count against the onset
# probe's egress time. Hand-made arrays.
#   .venv/bin/python tests/test_ml_deadline.py
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'analysis', 'ml'))
import deadline_check as D  # noqa: E402

# 60 probes every 2 ms. The switch clock is 5 s behind the collector's. A probe
# reaches s1's queue 0.4 ms after it is sent, waits qt there, and reaches the
# sink 1.5 ms after it leaves. Probes 30.. wait 30 ms (the burst), 20..29 ramp up.
n, period_ns, off = 60, 2_000_000, 5_000_000_000
seq = np.arange(n)
qt_us = np.zeros(n, dtype=np.int64)
qt_us[20:30] = 3000 * np.arange(1, 11)
qt_us[30:] = 30000
send = 10**12 + seq * period_ns
enq_us = (send + 400_000 - off) // 1000
eg_us = enq_us + qt_us
kt = 1000 * eg_us + off + 1_500_000
recv = np.ones(n, dtype=bool)

# ---- offset bounds ----------------------------------------------------------
lo, hi = D.offset_bounds_v1(kt, eg_us, seq, 10**12, period_ns, recv)
assert (lo, hi) == (off - 400_000, off + 1_500_000), (lo - off, hi - off)
# The lower bound comes from the probes that did not wait (0..19 here); a lost
# probe is ignored, whatever its fields hold.
recv2 = recv.copy()
recv2[5] = False
junk = eg_us.copy()
junk[5] -= 10**6
assert D.offset_bounds_v1(kt, junk, seq, 10**12, period_ns, recv2) == (lo, hi)

# ---- in time against the onset probe's egress -------------------------------
onsets = np.array([30])                     # the first probe that reports the burst
alarm = np.zeros(n, dtype=bool)
alarm[26:30] = True                         # first alarm: probe 26, sent 8 ms before probe 30
# Old rule (Milestone 3): the report of probe 26 (sent at 52 ms, waited 21 ms)
# is in hand at 73 ms, after probe 30 is sent (60 ms): late.
# New rule: probe 30 leaves s1 at 60 + 0.4 + 30 = 90.4 ms; probe 26 is in hand
# at 52 + 0.4 + 21 + 1.5 = 74.9 ms: in time by 15.5 ms with the true offset.
c = D.deadline_counts(alarm, onsets, kt, eg_us, recv, off, h=10)
assert (c['predicted'], c['in_time'], c['alarms'], c['tp_alarms'], c['tp_in_time']) == (1, 1, 4, 4, 4), c
assert np.allclose(c['lead_ms'], [15.5])
# Strict: the deadline is the egress of probe 29 (also waited 30 ms), 2 ms earlier.
assert np.allclose(D.deadline_counts(alarm, onsets, kt, eg_us, recv, off, h=10, strict=True)['lead_ms'], [13.5])
gone = recv.copy()
gone[29] = False                                    # then probe 28 (waited 27 ms): 56.4 + 27 = 83.4 ms
assert np.allclose(D.deadline_counts(alarm, onsets, kt, eg_us, gone, off, h=10, strict=True)['lead_ms'], [83.4 - 74.9])
# With the bounds the deadline moves by -0.4 and +1.5 ms.
assert np.allclose(D.deadline_counts(alarm, onsets, kt, eg_us, recv, lo, h=10)['lead_ms'], [15.1])
assert np.allclose(D.deadline_counts(alarm, onsets, kt, eg_us, recv, hi, h=10)['lead_ms'], [17.0])
# An alarm only on the probe just before the onset probe: both wait 30 ms, so it
# leaves s1 2 ms before probe 30 and needs 1.5 ms to the sink: in time by
# 0.5 ms. A slower path (4 ms) makes it late.
one = np.zeros(n, dtype=bool)
one[29] = True
assert np.allclose(D.deadline_counts(one, onsets, kt, eg_us, recv, off, h=10)['lead_ms'], [0.5])
slow = D.deadline_counts(one, onsets, kt + 2_500_000, eg_us, recv, off, h=10)
assert (slow['predicted'], slow['in_time'], slow['tp_in_time']) == (1, 0, 0) and np.allclose(slow['lead_ms'], [-2.0])
# The window is still h samples by send index: an alarm 12 samples before does not predict.
far = np.zeros(n, dtype=bool)
far[18] = True
c = D.deadline_counts(far, onsets, kt, eg_us, recv, off, h=10)
assert (c['predicted'], c['alarms'], c['tp_alarms']) == (0, 1, 0)
# An alarm on a probe that never arrived is in hand when the next probe arrives.
lost = recv.copy()
lost[26] = False
c = D.deadline_counts(alarm, onsets, kt, eg_us, lost, off, h=10)
assert np.allclose(c['lead_ms'], [90.4 - (54 + 0.4 + 24 + 1.5)]) and c['alarm_on_lost_probe'] == 1

# ---- a step of s1's clock against the collector's ---------------------------
m = 4000
kt2 = 10**12 + 2_000_000 * np.arange(m) + 1_500_000
eg2 = (kt2 - 1_500_000 - off) // 1000
assert D.clock_step(kt2, eg2) is None
stall = kt2.copy()
stall[1500:1900] += 300_000_000                      # reports held back for a while: no step
assert D.clock_step(stall, eg2) is None
back = eg2.copy()
back[2500:] -= 672_000                               # s1's clock falls 672 ms behind
assert D.clock_step(kt2, back) == 2500 and D.clock_step(stall, back) == 2500
ahead = eg2.copy()
ahead[1200:] += 40_000
assert D.clock_step(kt2, ahead) == 1200
tail = kt2.copy()
tail[-300:] += 50_000_000                            # the run ends in a stall: too short to call a step
assert D.clock_step(tail, eg2) is None
# A deadline uses the offset of its onset probe: with one offset per sample.
offs = np.full(n, off)
offs[30:] += 7_000_000
c = D.deadline_counts(alarm, onsets, kt, eg_us, recv, offs, h=10)
assert np.allclose(c['lead_ms'], [15.5 + 7.0])


# stall_rule_check.both_rules: the same alarms scored with the runs' own stall
# flag and with another one; the runs themselves are not modified.
def _test_both_rules():
    import metrics as M
    import stall_rule_check as S
    n = 400
    q = np.zeros(n)
    in_burst = np.zeros(n, dtype=bool)
    in_burst[100:120] = in_burst[300:320] = True
    run = {'q': q, 'qt': np.zeros(n), 'in_burst': in_burst, 'onsets': np.array([100, 300]),
           'stall': np.zeros(n, dtype=bool), 'period_ms': 2.0}
    alarm = np.zeros(n, dtype=bool)
    alarm[95] = True                                   # predicts the first burst only
    flag = np.zeros(n, dtype=bool)
    flag[295] = True                                   # a stall just before the second burst
    r = S.both_rules([run], [alarm], 10, [flag], M.evaluate)
    assert r['first']['bursts'] == 2 and r['first']['recall'] == 0.5
    assert r['corrected']['bursts'] == 1 and r['corrected']['recall'] == 1.0
    assert not run['stall'].any()


_test_both_rules()
print('ok')
