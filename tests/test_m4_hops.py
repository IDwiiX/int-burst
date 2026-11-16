#!/usr/bin/env python3
# Analysis readers on v1 (Milestones 1-3) and v2 (Milestone 4) collector CSVs.
#   .venv/bin/python tests/test_m4_hops.py
import io
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'analysis'))
sys.path.insert(0, os.path.join(HERE, '..', 'analysis', 'm4'))
from analyze import label_bursts, load_series  # noqa: E402
from hops import V1_COLS, V2_COLS, read_hops, summary  # noqa: E402

# Probes 0..5 through s1 (hop 0) and s2 (hop 1); probe 3 is lost.
V1 = 'ktime_ns,probe_seq,hop_index,swid,qdepth,qtime_us,egress_ts_us\n' + ''.join(
    '%d,%d,1,2,0,50,%d\n%d,%d,0,1,%d,%d,%d\n' % (
        1000 * s, s, 9000 + s, 1000 * s, s, q, 1333 * q, 8000 + s)
    for s, q in zip((0, 1, 2, 4, 5), (0, 3, 9, 9, 2)))
V2 = ('ktime_ns,probe_seq,hop_index,swid,qdepth,qtime_us,egress_ts_us,version,flags,send_ns,'
      'ingress_ts_us,arr_cnt,last_data_qdepth,last_data_qtime_us,last_data_ts_us\n') + ''.join(
    '%d,%d,1,2,0,50,%d,2,0,%d,%d,0,0,0,0\n%d,%d,0,1,0,40,%d,2,1,%d,%d,%d,%d,%d,%d\n' % (
        1000 * s, s, 9000 + s, 9007199254740993 + s, 8990 + s,
        1000 * s, s, 8000 + s, 9007199254740993 + s, 7990 + s, 7 * s, q, 4000 * q, 7999 + s)
    for s, q in zip((0, 1, 2, 4, 5), (0, 3, 9, 9, 2)))

# The Milestone 1-3 reader works on both: same seven leading columns, and in v2
# qdepth / qtime_us are still the probe's own.
for text, own in ((V1, [0, 3, 9, 9, 9, 2]), (V2, [0, 0, 0, 0, 0, 0])):
    s, filled = load_series(pd.read_csv(io.StringIO(text)), 0)
    assert filled == 1 and list(s['filled']) == [False, False, False, True, False, False]
    assert list(s['qdepth']) == own, list(s['qdepth'])
in_burst, onsets, _ = label_bursts(load_series(pd.read_csv(io.StringIO(V1)), 0)[0]['qdepth'].to_numpy(),
                                   Q=9, k=3)
assert list(onsets) == [2]

# read_hops gives one layout for both formats.
v1, v2 = read_hops(io.StringIO(V1)), read_hops(io.StringIO(V2))
assert list(v1.columns) == list(v2.columns) == V1_COLS + V2_COLS
# A file of the Milestone 5 collector has one more column, arr_since; it is kept
# as it is, and files without it do not get one.
V3 = '\n'.join(line + (',arr_since' if i == 0 else ',%d' % (i % 3)) for i, line in enumerate(V2.strip().split('\n'))) + '\n'
v3 = read_hops(io.StringIO(V3))
assert list(v3.columns) == V1_COLS + V2_COLS + ['arr_since'] and v3[V1_COLS + V2_COLS].equals(v2)
assert list(v3['arr_since']) == [i % 3 for i in range(1, 11)] and str(v3['arr_since'].dtype) == 'Int64'
assert len(v1) == len(v2) == 10
assert (v1['version'] == 0).all() and v1[V2_COLS[1:]].isna().all().all()
assert (v2['version'] == 2).all() and not v2[V2_COLS[1:]].isna().any().any()
assert v1[V1_COLS].equals(pd.read_csv(io.StringIO(V1)))
h0 = v2[v2['hop_index'] == 0].reset_index(drop=True)
assert list(h0['flags']) == [1] * 5 and list(h0['arr_cnt']) == [0, 7, 14, 28, 35]
assert list(h0['last_data_qdepth']) == [0, 3, 9, 9, 2]
assert list(h0['last_data_qtime_us']) == [0, 12000, 36000, 36000, 8000]
# send_ns is kept exact (2**53 + 1 is not representable as float64).
assert int(h0['send_ns'][0]) == 2**53 + 1 and int(h0['send_ns'][4]) == 2**53 + 6
# In v2 the backlog a priority-queue probe reports is last_data_qdepth, not its own.
assert np.array_equal(h0['last_data_qdepth'].to_numpy(dtype=float), [0, 3, 9, 9, 2])

# The sanity summary lists v2 hops only; a v1 file has just the row count.
assert summary(v1) == ['10 rows, versions [0]']
lines = summary(v2)
assert len(lines) == 3 and lines[1].startswith('hop 0 (swid [1]): 5 probes;'), lines
assert 'arr_cnt 0 -> 35' in lines[1] and 'last_data_qdepth max 9' in lines[1], lines[1]

try:
    read_hops(io.StringIO('a,b\n1,2\n'))
    raise AssertionError('accepted a file that is not a collector CSV')
except ValueError:
    pass
print('ok')
