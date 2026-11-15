#!/usr/bin/env python3
# Probe loss split by s1's queue state at enqueue (check_csv.loss_by_queue_state).
#   .venv/bin/python tests/test_check_csv.py
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'analysis'))
from check_csv import data_queue_depth, loss_by_queue_state  # noqa: E402

P = 2000   # probe period, us
# Received hop-0 rows: (seq, qdepth, qtime_us, egress_ts_us); enqueue = egress - qtime.
rows = [(0, 0, 100, 100),          # enq 0, empty queue
        (1, 0, 100, 2100),         # enq 2000
        (2, 64, 1000, 5000),       # enq 4000; departs at 5000 seeing a full queue
        # 3 missing: enq ~ 4000 + 2000 = 6000; last departure before it (5000) saw 64 -> full
        (4, 64, 1000, 9000),       # enq 8000
        # 5 missing: enq ~ 10000; last departure (9000) saw 64 -> full
        (6, 10, 500, 12500),       # enq 12000
        (7, 0, 100, 14100),        # enq 14000
        # 8 missing: enq ~ 16000; last departure (14100) saw 0 -> not full
        (9, 0, 100, 18100)]        # enq 18000
        # 10 missing (sent 11): enq ~ 20000; last departure (18100) saw 0 -> not full


def frame(rows, offset=0):
    return pd.DataFrame([{'probe_seq': s, 'qdepth': q, 'qtime_us': qt,
                          'egress_ts_us': (eg + offset) % 2**32} for s, q, qt, eg in rows])


r = loss_by_queue_state(frame(rows), n_sent=11, period_us=P, full_depth=60)
assert (r['lost'], r['lost_full'], r['lost_not_full']) == (4, 2, 2), r
assert r['loss'] == 4 / 11 and r['loss_full'] == 2 / 11 and r['loss_not_full'] == 2 / 11, r
# egress_ts_us is the low 32 bits of a us counter: a wrap inside the run changes nothing.
r2 = loss_by_queue_state(frame(rows, offset=2**32 - 6000), n_sent=11, period_us=P, full_depth=60)
assert (r2['lost_full'], r2['lost_not_full']) == (2, 2), r2
# A probe missing before the first received one is placed from the next received one.
lead = [(1, 64, 1000, 3000), (2, 64, 1000, 5000)]     # seq 0 enq ~ 2000 - 2000 = 0
r3 = loss_by_queue_state(frame(lead), n_sent=3, period_us=P, full_depth=60)
assert r3['lost'] == 1 and r3['lost_not_full'] == 1, r3   # no departure before t=0: not full
# Nothing lost.
r4 = loss_by_queue_state(frame(rows[:2]), n_sent=2, period_us=P, full_depth=60)
assert r4['lost'] == 0 and r4['loss'] == 0.0, r4

# Which column holds the depth of the queue with the data in it: the probe's
# own qdepth when it shares that queue (v1 files, v2 fifo), last_data_qdepth
# when every probe took the priority queue (v2 prio: flags bit 0 set).
v1 = pd.DataFrame({'qdepth': [0, 5, 9]})
fifo = pd.DataFrame({'qdepth': [0, 5, 9], 'flags': [0, 0, 0], 'last_data_qdepth': [30, 30, 30]})
prio = pd.DataFrame({'qdepth': [0, 0, 0], 'flags': [1, 1, 1], 'last_data_qdepth': [0, 12, 40]})
old_rows = pd.DataFrame({'qdepth': [3, 4], 'flags': [float('nan')] * 2,
                         'last_data_qdepth': [float('nan')] * 2})     # v1 hops in a v2 file
assert list(data_queue_depth(v1)) == [0, 5, 9] and list(data_queue_depth(fifo)) == [0, 5, 9]
assert list(data_queue_depth(prio)) == [0, 12, 40] and list(data_queue_depth(old_rows)) == [3, 4]
print('ok')
