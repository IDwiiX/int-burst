#!/usr/bin/env python3
# Paper, plan item 11: the independent simulation (paper/analysis/replica_sim.py):
# its queue on a hand-worked case, and its traffic against a recorded schedule.
#   .venv/bin/python paper/tests/test_replica_sim.py
import csv
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'analysis'))
import replica_sim as R  # noqa: E402

# ---- the queue: 1000 pkt/s, three arrivals within 0.2 ms ------------------------
# The first leaves at once, the others 1 ms apart. D: packets left behind at
# departure; A: packets waiting on arrival.
t = [0.0, 0.0001, 0.0002, 0.0050]
dep, D, A = R.fifo(t, 1000.0)
assert np.allclose(dep, [0.0, 0.001, 0.002, 0.005]) and list(D) == [0, 1, 0, 0] and list(A) == [0, 0, 1, 0]
# Room for one waiting packet: the third finds it taken and is dropped.
dep, D, A = R.fifo(t, 1000.0, cap=1)
assert np.isnan(dep[2]) and D[2] == -1 and np.allclose(dep[[0, 1, 3]], [0.0, 0.001, 0.005])
# W = D / lambda: the packets left behind are the arrivals during the wait.
t = np.arange(200) / 900.0
dep, D, _ = R.fifo(t, 750.0)
k = slice(0, 150)                                  # later ones have too few arrivals behind them
assert np.all(np.abs((dep - t)[k] * 900.0 - D[k]) <= 1.0) and D[149] > 20

# ---- the traffic: a seed's schedule is the recorded one --------------------------
read = lambda f: dict(l.strip().split('=', 1) for l in open(os.path.join(R.K.ROOT, f)) if '=' in l)
for run, seed in (('m4-fifo-101', 101), ('m5-fifo-201', 201), ('m5b-fifo-231', 231)):
    log = csv.DictReader(open(os.path.join(R.K.ROOT, 'data/%s.sched' % run)))
    # One entry per ON period: the log repeats a period's row when another flow changes.
    rec = sorted({(int(r['burst_id']), int(r['flow']), float(r['rate'])): int(r['planned_ns'])
                  for r in reversed([r for r in log if r['state'] == '1'])}.items(), key=lambda x: x[1])
    sch = sorted(R.schedule(seed, 92.0))
    sent = read('data/%s.bsent' % run)
    assert len(sch) == int(sent['bursts']) and len(R.background(seed)) == int(sent['sent']), run
    first = min(s for s, _, _, _ in sch)
    for (_, flow, rate), ns in rec:
        near = min((x for x in sch if x[3] == flow), key=lambda x: abs(x[0] - first - (ns - rec[0][1]) / 1e9))
        assert abs(near[0] - first - (ns - rec[0][1]) / 1e9) < 1e-3 and abs(near[2] - rate) < 0.051, (run, flow, ns)
kv = read('data/m5-fifo-201.run')
assert (float(kv['shape_rate']) - float(kv['probe_rate']), int(kv['depth'])) == (R.DATA_MU, R.DEPTH)

# ---- the scorer: one onset at 1.0 s, the build-up lasts to 1.1 s ------------------
r = {'k': np.array([0.97, 0.99, 1.05, 1.5]), 'on': np.array([1.0]), 'en': np.array([1.1])}
# 0.97 is too early for 20 ms, 0.99 is right, 1.05 is inside and dropped, 1.5 is false.
assert R.counts(r, np.ones(4, bool), 0.02) == (1, 3, 1, 1)
print('ok')
