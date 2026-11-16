#!/usr/bin/env python3
# The onset-shift diagnostic (analysis/m4/onset_shift.py) on made-up onsets and
# on hand-made hop rows.
#   .venv/bin/python tests/test_m4_onset_shift.py
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'analysis', 'm4'))
from onset_shift import explain, slopes  # noqa: E402

slope = np.array([50.0, 100.0, 200.0, 250.0, 400.0])        # pkt/s above 250

# One extra packet in the fifo count: shift = 1 packet / slope.
r = explain(1000.0 / slope, slope)
assert abs(r['count']['packets'] - 1.0) < 1e-9 and r['count']['residual_rms_ms'] < 1e-9
assert r['update']['residual_rms_ms'] > 5 and abs(r['shift_x_slope_packets']['median'] - 1.0) < 1e-9
assert r['rank_correlation_shift_vs_ms_per_packet'] > 0.99
assert r['share_shift_0_to_update_interval'] == 0.4         # only the two steepest ramps

# The 4 ms update interval: the same 2 ms at every slope.
r = explain(np.full(5, 2.0), slope)
assert r['update']['ms'] == 2.0 and r['update']['residual_rms_ms'] < 1e-9
assert r['count']['residual_rms_ms'] > 0.5 and r['share_shift_0_to_update_interval'] == 1.0
assert r['no_shift']['residual_rms_ms'] == 2.0

# Slope at an onset: the queue is fed 650 pkt/s (400 above the data's 250) from
# sample 100 on, so the fifo depth grows 0.8 packets per sample and reaches 20
# at sample 125. Over the 20 ms before that onset the slope is 400 pkt/s.
n = 300
k = np.arange(n)
data = np.where(k >= 100, 1.3, 0.0)                         # packets per 2 ms
arr = np.floor(np.cumsum(data)).astype(np.int64)
depth = np.clip(np.floor(0.8 * (k - 100)), 0, 64).astype(int)
ingress = 1_000_000 + 2000 * k
g = pd.DataFrame({'probe_seq': k, 'flags': 0, 'qdepth': depth, 'qtime_us': 0,
                  'egress_ts_us': ingress + 100, 'ingress_ts_us': ingress, 'arr_cnt': arr,
                  'last_data_qdepth': 0, 'last_data_ts_us': ingress})
s = slopes(g, 20.0)
assert len(s) == 1 and abs(s[0] - 400.0) < 30.0, s
print('ok')
