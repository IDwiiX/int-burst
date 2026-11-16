#!/usr/bin/env python3
# Milestone 4 ground truth, clock unwrapping and offset bounds on hand-made hops.
#   .venv/bin/python tests/test_m4_truth.py
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'analysis', 'm4'))
from truth import (U32, backlog_samples, match_onsets, matched_pairs, mode_of, offset_bounds,  # noqa: E402
                   switch_times, truth, unwrap_u32)

# u32 microsecond timestamps wrap after 71.6 minutes: shorter than the campaign.
assert list(unwrap_u32([U32 - 3000, U32 - 1000, 1000, 3000])) == [U32 - 3000, U32 - 1000,
                                                                 U32 + 1000, U32 + 3000]
assert list(unwrap_u32([5, 5, 9])) == [5, 5, 9]


def hops(egress, own_q, ld_q=None, ld_age=None, flags=0, ing_age=200, offset_ns=10**12,
         to_switch_us=None, to_sink_us=None):
    """Hop rows of one switch. egress: true switch-clock us (may exceed 2^32)."""
    n = len(egress)
    egress = np.asarray(egress, dtype=np.int64)
    ld_age = np.full(n, 500) if ld_age is None else np.asarray(ld_age)
    to_switch = np.full(n, 300) if to_switch_us is None else np.asarray(to_switch_us)
    to_sink = np.full(n, 3000) if to_sink_us is None else np.asarray(to_sink_us)
    return pd.DataFrame({
        'probe_seq': np.arange(n), 'flags': flags, 'qdepth': own_q,
        'egress_ts_us': egress % U32, 'ingress_ts_us': (egress - ing_age) % U32,
        'last_data_qdepth': np.zeros(n, dtype=int) if ld_q is None else ld_q,
        'last_data_ts_us': (egress - ld_age) % U32,
        'send_ns': 1000 * (egress - ing_age - to_switch) + offset_ns,
        'ktime_ns': 1000 * (egress + to_sink) + offset_ns})


# Times around the wrap: ingress and last_data fall before it, egress after.
eg = U32 - 3000 + 2000 * np.arange(4)           # the wrap is between probes 1 and 2
g = hops(eg, own_q=[0, 1, 2, 3], ld_age=[500, 500, 2500, 500], ing_age=1500)
e, i, l = switch_times(g)
assert list(e) == list(eg) and list(i) == list(eg - 1500), (e, i)
assert list(l) == list(eg - np.array([500, 500, 2500, 500])), l
assert g['egress_ts_us'][2] < g['ingress_ts_us'][2]         # the raw values did wrap

# Offset bounds: the true offset is 1e12 ns. The probes took 300 or 250 us to
# reach the switch and 3000 or 2600 us from its egress to the sink, so the
# bounds are the offset minus the shortest way in and plus the shortest way out.
g = hops(eg, own_q=[0, 0, 0, 0], to_switch_us=[300, 250, 400, 300], to_sink_us=[3000, 3100, 2600, 4000])
lo, hi = offset_bounds(g)
assert (lo, hi) == (10**12 - 250_000, 10**12 + 2_600_000), (lo, hi)

# Mode comes from the flags; a run cannot be half and half.
assert mode_of(hops(eg, [0] * 4, flags=0)) == 'fifo' and mode_of(hops(eg, [0] * 4, flags=1)) == 'prio'
try:
    mode_of(hops(eg, [0] * 4, flags=[0, 1, 1, 1]))
    raise AssertionError('mixed flags accepted')
except ValueError:
    pass

# Backlog samples. fifo: the probes' own depth at their egress, whatever the
# (stale) last_data register says. prio: the register, at the time it was
# written, once per write.
g = hops(1000 + 2000 * np.arange(5), own_q=[0, 5, 9, 4, 0], ld_q=[30, 30, 30, 30, 30])
t, w = backlog_samples(g, 'fifo')
assert list(t) == [1000, 3000, 5000, 7000, 9000] and list(w) == [0, 5, 9, 4, 0]
# Probes 1 and 2 read the same register write (at 2600 us); probe 3 a new one.
g = hops(1000 + 2000 * np.arange(5), own_q=[0] * 5, flags=1, ld_q=[0, 7, 7, 12, 3],
         ld_age=[900, 400, 2400, 100, 1500])
t, w = backlog_samples(g, 'prio')
assert list(t) == [100, 2600, 6900, 7500] and list(w) == [0, 7, 12, 3], (t, w)

# Bursts on the 2 ms grid: W >= 20 for >= 10 ms, gaps < 100 ms merged.
#   samples  0..9: 0 | 10..17: 25 (16 ms, burst) | 18..49: 0 (64 ms gap, merged)
#   50..59: 22 (burst) | 60..119: 0 (120 ms gap) | 120..122: 40 (6 ms, too short)
#   123..199: 0
w = np.zeros(200, dtype=int)
w[10:18], w[50:60], w[120:123] = 25, 22, 40
g = hops(1_000_000 + 2000 * np.arange(200), own_q=w)
tr = truth(g)
assert tr['mode'] == 'fifo' and len(tr['grid_us']) == 200 and list(tr['W']) == list(w)
assert list(tr['onsets_us']) == [1_000_000 + 2000 * 10], tr['onsets_us']
assert list(tr['ends_us']) == [1_000_000 + 2000 * 60], tr['ends_us']
assert tr['in_burst'][10:60].all() and tr['in_burst'].sum() == 50
# The same backlog seen through the priority lane gives the same bursts: the
# register is written every 4 ms (every second probe) and read 300 us later.
age = np.where(np.arange(200) % 2 == 0, 300, 2300)
ld_q = w[(np.arange(200) // 2) * 2]
tp = truth(hops(1_000_000 + 2000 * np.arange(200), own_q=np.zeros(200, dtype=int), flags=1,
                ld_q=ld_q, ld_age=age))
assert tp['mode'] == 'prio' and len(tp['onsets_us']) == 1
assert abs(int(tp['onsets_us'][0]) - int(tr['onsets_us'][0])) <= 2000, tp['onsets_us']
# A lost probe leaves a hole in the samples; the grid holds the last value.
tr2 = truth(g.drop(index=[12, 13]).reset_index(drop=True))
assert list(tr2['onsets_us']) == list(tr['onsets_us']) and len(tr2['grid_us']) == 200

# The u32 wrap inside a run, in the middle of the first burst (between samples
# 14 and 15): the truth and the offset bounds are those of the same run 20 s
# earlier on the switch clock, moved by 20 s. fifo and prio.
SHIFT = 20_000_000
late = U32 - 2000 * 15 + 2000 * np.arange(200)
for kw in (dict(own_q=w), dict(own_q=np.zeros(200, dtype=int), flags=1, ld_q=ld_q, ld_age=age)):
    ga, gb = hops(late - SHIFT, **kw), hops(late, **kw)
    assert (np.diff(gb['egress_ts_us']) < 0).sum() == 1 and not (np.diff(ga['egress_ts_us']) < 0).any()
    ta, tb = truth(ga), truth(gb)
    for key in ('grid_us', 'onsets_us', 'ends_us'):
        assert list(tb[key]) == list(ta[key] + SHIFT), key
    assert list(tb['W']) == list(ta['W']) and len(tb['onsets_us']) == 1
    assert list(tb['in_burst']) == list(ta['in_burst'])
    assert offset_bounds(gb) == offset_bounds(ga), (offset_bounds(ga), offset_bounds(gb))
# A register last written before the wrap and read by probes after it: one
# write, 1500 us before the first probe left. (A run's unwrapped clock starts
# at its first probe's raw value, here 1000, so that write is at -500.)
g = hops(U32 + 1000 + 2000 * np.arange(3), own_q=[0] * 3, flags=1, ld_q=[4, 4, 4], ld_age=[1500, 3500, 5500])
t, wq = backlog_samples(g, 'prio')
assert list(t) == [-500] and list(wq) == [4], (t, wq)

# The one campaign run that holds the wrap of s1's clock (1.4 s into it), if its
# CSV is here: an excluded seed, used only for this check.
WRAP_RUN = os.path.join(HERE, '..', 'data', 'm4-fifo-123.csv')
if os.path.exists(WRAP_RUN):
    from hops import read_hops
    df = read_hops(WRAP_RUN)
    g = (df[(df['hop_index'] == 0) & (df['version'] == 2)].sort_values('probe_seq')
         .drop_duplicates('probe_seq').reset_index(drop=True))
    raw = g['egress_ts_us'].to_numpy(dtype=np.int64)
    assert (np.diff(raw) < -(U32 // 2)).sum() == 1
    e, i, l = switch_times(g)
    assert (np.diff(e) > 0).all() and (e - i >= 0).all() and (e - i < 1_000_000).all()
    assert (e - l >= 0).all()
    tr = truth(g)
    assert (np.diff(tr['grid_us']) == 2000).all() and tr['grid_us'][-1] > U32
    assert abs(len(tr['grid_us']) * 2000 - 90_000_000) < 1_000_000       # 90 s, not 90 s + 71.6 min
    lo, hi = offset_bounds(g)
    assert 0 < hi - lo < 10_000_000, (lo, hi)                           # bounds a few ms apart
    print('wrap run: %d bursts, offset bounds %.3f ms apart' % (len(tr['onsets_us']), (hi - lo) / 1e6))

# Onsets matched one to one within a tolerance (ms here).
assert match_onsets([100, 500, 900], [108, 530, 895, 1200], tol=20) == 2
assert match_onsets([100, 110], [105], tol=20) == 1 and match_onsets([], [5], tol=20) == 0
# The pairs themselves, as indices into the two lists.
assert matched_pairs([100, 500, 900], [108, 530, 895, 1200], tol=20) == [(0, 0), (2, 2)]
print('ok')
