#!/usr/bin/env python3
# The arithmetic behind the Phase 3 acceptance checks (analysis/m4/calibrate.py).
#   .venv/bin/python tests/test_m4_calibrate.py
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'analysis', 'm4'))
from calibrate import (backlog_at, count_diff, match_share, onset_differences,  # noqa: E402
                       scheduled_packets, slope_through_origin)

S = 1_000_000_000
# Background sender's edge log: total rate from each edge on. 0 before the
# first edge; 200 pkt/s from 1 s, 500 from 2 s, 300 from 2.5 s, 0 from 4 s.
sched = pd.DataFrame({'t_mono_ns': [1 * S, 2 * S, 5 * S // 2, 4 * S],
                      'bg_rate': [200.0, 500.0, 300.0, 0.0]})
assert scheduled_packets(sched, 0, 10 * S) == 200 + 250 + 450
# A window inside the log: 0.5 s at 200, 0.5 s at 500, 0.25 s at 300.
assert scheduled_packets(sched, 3 * S // 2, 11 * S // 4) == 100 + 250 + 75
# Before the first edge and after the last one nothing is scheduled.
assert scheduled_packets(sched, 0, S // 2) == 0 and scheduled_packets(sched, 5 * S, 6 * S) == 0

# Burst counts within +-15% of the fifo count.
assert count_diff(20, 23) == 0.15 and count_diff(20, 17) == 0.15 and count_diff(20, 24) == 0.2
assert count_diff(0, 0) == 0.0 and count_diff(0, 1) == float('inf')

# Onsets matched across modes within 20 ms, as a share of the larger count.
fifo = [100.0, 500.0, 900.0, 1500.0]
prio = [112.0, 495.0, 930.0, 1500.0, 2000.0]
n, share = match_share(fifo, prio, 20.0)
assert n == 3 and share == 3 / 5, (n, share)
assert match_share([], [], 20.0) == (0, 1.0)
# How far apart the matched onsets are (fifo - prio), and which ones found no partner.
od = onset_differences(fifo, prio, 20.0)
assert od == {'matched_fifo_minus_prio_ms': {'median': 0.0, 'min': -12.0, 'max': 5.0},
              'unmatched_fifo_ms': [900.0], 'unmatched_prio_ms': [930.0, 2000.0]}, od
assert onset_differences([], [7.0], 20.0) == {'matched_fifo_minus_prio_ms': None,
                                              'unmatched_fifo_ms': [], 'unmatched_prio_ms': [7.0]}
# Counts can agree while the onsets do not line up: 4 vs 4, none within 20 ms.
assert count_diff(4, 4) == 0.0 and match_share(fifo, [x + 50 for x in fifo], 20.0) == (0, 0.0)

# Delay per queued packet: 4 ms in prio (1 / 250 pkt/s).
assert slope_through_origin([1, 5, 10], [4, 20, 40]) == 4.0
assert slope_through_origin([], []) is None

# The backlog on the 2 ms grid at given switch times: the grid point at or
# before each time, clipped to the grid's ends. A data packet that left at
# 5000 us after waiting 4100 us arrived at 900 us, when the backlog was 3.
grid, W = np.array([0, 2000, 4000, 6000]), np.array([3, 7, 9, 1])
assert list(backlog_at(grid, W, np.array([900, 2000, 5999, -50, 99999]))) == [3, 7, 9, 3, 1]
print('ok')
