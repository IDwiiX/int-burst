#!/usr/bin/env python3
# The stall rule of analysis/m4/stalls.py on hand-made hop rows: the same 30 ms
# freeze of s1 is 30 ms of stall in fifo and in prio, and ordinary fifo
# queueing is none.
#   .venv/bin/python tests/test_m4_stalls.py
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'analysis', 'm4'))
from stalls import stalls, summary, unexplained_ms  # noqa: E402
from truth import U32  # noqa: E402

SLOT = 1e6 / 750.0                      # us per packet at 750 pkt/s


def rows(seq, ingress, egress, arr):
    ingress, egress = np.asarray(ingress, dtype=float), np.asarray(egress, dtype=float)
    return pd.DataFrame({'probe_seq': seq, 'egress_ts_us': np.round(egress).astype(np.int64) % U32,
                         'ingress_ts_us': np.round(ingress).astype(np.int64) % U32,
                         'qtime_us': np.round(egress - ingress).astype(np.int64),
                         'arr_cnt': np.asarray(arr, dtype=np.int64) % U32})


def fifo_run(n, data_per_probe, freeze_at=None, freeze_us=0, drop=()):
    """A work-conserving 750 pkt/s FIFO fed a probe every 2 ms and
    data_per_probe[k] data packets just before probe k. s1 serves nothing for
    freeze_us starting when probe freeze_at arrives."""
    t_free, ing, eg, arr, a = 0.0, [], [], [], 0
    for k in range(n):
        t = 1_000_000 + 2000.0 * k
        if k == freeze_at:
            t_free = max(t_free, t) + freeze_us
        for _ in range(int(data_per_probe[k])):
            t_free = max(t_free, t) + SLOT
            a += 1
        t_free = max(t_free, t) + SLOT
        ing.append(t)
        eg.append(t_free)
        arr.append(a)
    keep = [k for k in range(n) if k not in set(drop)]
    return rows(np.array(keep), np.array(ing)[keep], np.array(eg)[keep], np.array(arr)[keep])


n = 400
burst = np.where((np.arange(n) >= 50) & (np.arange(n) < 150), 2, 0)     # 1000 pkt/s of data for 200 ms

# Ordinary fifo queueing: the queue grows to dozens of packets and probes wait
# tens of ms, with up to 2 data packets between two probes. No stall.
g = fifo_run(n, burst)
assert g['qtime_us'].max() > 40_000
x = unexplained_ms(g, 'fifo', 750.0)
assert x.max() < 0.01, x.max()
s = stalls(g, 'fifo', 750.0)
assert s['stalls'] == 0 and s['stall_ms'] == 0.0 and abs(s['recorded_ms'] - (g['egress_ts_us'].iloc[-1] - g['egress_ts_us'].iloc[0]) / 1e3) < 1e-9
# Milestone 2's rule would flag these gaps: 3 packets take 4 ms, twice the probe spacing.
assert (np.diff(g['egress_ts_us']) >= 3900).any()

# A 30 ms freeze in the middle of the burst, and one while the queue is empty.
for at in (100, 300):
    s = stalls(fifo_run(n, burst, freeze_at=at, freeze_us=30_000), 'fifo', 750.0)
    assert s['stalls'] == 1 and abs(s['stall_ms'] - 30.0) < 0.05 and abs(s['longest_ms'] - 30.0) < 0.05, (at, s)
# Probes lost around the freeze are counted as served: the stall only shrinks.
s = stalls(fifo_run(n, burst, freeze_at=100, freeze_us=30_000, drop=[100, 101, 102]), 'fifo', 750.0)
assert s['stalls'] == 1 and 30.0 - 3 * SLOT / 1e3 - 0.05 < s['stall_ms'] <= 30.0
# A freeze shorter than the limit is not a stall.
assert stalls(fifo_run(n, burst, freeze_at=100, freeze_us=3_000), 'fifo', 750.0)['stalls'] == 0


def prio_run(n, freeze_at=None, freeze_us=0, slow_from=None, slow_us=0):
    """The priority queue: a probe leaves 100 us after it arrives, unless s1 is
    frozen; while it catches up (or is slowed) probes leave slow_us apart."""
    t_free, ing, eg = 0.0, [], []
    for k in range(n):
        t = 1_000_000 + 2000.0 * k
        if k == freeze_at:
            t_free = max(t_free, t) + freeze_us
        step = slow_us if slow_from is not None and k >= slow_from else 100.0
        t_free = max(t_free, t) + step
        ing.append(t)
        eg.append(t_free)
    return rows(np.arange(n), ing, eg, np.zeros(n))


# prio, no stall: the data queue's state is not the probes' business.
assert stalls(prio_run(n), 'prio', 750.0)['stalls'] == 0
# The same 30 ms freeze: 15 probes pile up and leave 0.1 ms apart afterwards.
# Only the first one's wait is a gap in the departures: 30 ms, as in fifo.
g = prio_run(n, freeze_at=100, freeze_us=30_000)
assert (g['qtime_us'] > 4000).sum() >= 13
s = stalls(g, 'prio', 750.0)
assert s['stalls'] == 1 and abs(s['stall_ms'] - 30.0) < 0.2, s
# The clock wrap inside the run changes nothing.
g2 = g.copy()
for c in ('egress_ts_us', 'ingress_ts_us'):
    g2[c] = (g2[c] + U32 - 1_300_000) % U32
assert (np.diff(g2['egress_ts_us']) < 0).sum() == 1 and stalls(g2, 'prio', 750.0) == s

# Per transport.
rows_ = [dict(stalls(prio_run(n, freeze_at=100, freeze_us=30_000), 'prio', 750.0), mode='prio'),
         dict(stalls(prio_run(n), 'prio', 750.0), mode='prio'),
         dict(stalls(fifo_run(n, burst), 'fifo', 750.0), mode='fifo')]
by = summary(rows_)
assert by['prio']['runs'] == 2 and by['prio']['stalls'] == 1 and abs(by['prio']['stall_ms'] - 30.0) < 0.2
assert by['fifo']['stall_ms'] == 0.0 and by['fifo']['share'] == 0.0 and 0.018 < by['prio']['share'] < 0.02
print('ok')
