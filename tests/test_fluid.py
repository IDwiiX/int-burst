#!/usr/bin/env python3
# Fluid queue model on hand-checked schedules.
#   .venv/bin/python tests/test_fluid.py
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'analysis'))
from fluid import metrics, simulate  # noqa: E402

P = dict(R=750.0, probe=500.0, depth=64.0, t_probe0=0.977, period=0.002, Q=20, k=5, merge=50)
T0 = P['t_probe0']

# One flow at 400 pps for 0.2 s from the first probe: arrivals 900, so the queue
# rises at +150 pkt/s to 30, then drains at -250 pkt/s (probes alone) in 0.12 s.
sched = [(T0, T0 + 0.2, 400.0, 0)]
ts, qs, arr, ramps = simulate(sched, 1.0, **{k: P[k] for k in ('R', 'probe', 'depth', 't_probe0', 'period')})
assert len(ts) == 500 and abs(ts[0] - T0) < 1e-12
assert abs(qs[50] - 150 * 0.1) < 1e-6                      # 100 ms in: 15 packets
assert abs(qs.max() - 30) < 1e-6 and abs(qs[100] - 30) < 1e-6   # sample at the OFF edge
assert qs[200] == 0.0 and arr[0] == 900 and arr[150] == 500
assert len(ramps) == 1 and ramps[0][0] == 0 and abs(ramps[0][1] - 30) < 1e-6 and ramps[0][2] == 150
m = metrics(sched, 1.0, **P)
# q >= 20 from 133.3 ms to 200 + 40 ms: one burst; never full, nothing lost.
assert m['bursts'] == 1 and m['ramps'] == 1 and m['ramps_reach_Q'] == 1 and m['hit_share'] == 1.0, m
assert m['full_frac'] == 0.0 and m['probe_loss'] == 0.0, m
assert abs(m['slope_p50'] - 150 * 0.002) < 1e-9, m          # pkt per probe period

# A ramp that stops below Q: 0.1 s at +150 pkt/s tops out at 15 packets.
m = metrics([(T0, T0 + 0.1, 400.0, 0)], 1.0, **P)
assert m['ramps'] == 1 and m['ramps_reach_Q'] == 0 and m['bursts'] == 0, m

# Peak load for the whole second: arrivals 1400, +650 pkt/s, full (>= 60) after
# 92.3 ms and at the 64-packet cap after 98.5 ms, where (1400-750)/1400 of the
# arrivals, probes included, are dropped.
m = metrics([(T0, T0 + 1.0, 900.0, 0)], 1.0, **P)
assert abs(m['full_frac'] - (1 - 60 / 650)) < 0.003, m
assert abs(m['probe_loss'] - (1 - 64 / 650) * 650 / 1400) < 0.003, m
assert m['peak_pps'] == 1400 and m['bursts'] == 1, m
print('ok')
