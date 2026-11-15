#!/usr/bin/env python3
# Milestone 4 ground truth and clocks (SPEC.md, "Ground truth" and the dated
# note on the clock offset), from the hop rows of one switch in a v2 recording.
#
# Ground truth: the backlog W(t) of the queue that holds data, on the switch's
# clock, on a 2 ms grid. A burst is W >= 20 for >= 10 ms, gaps < 100 ms merged.
#   fifo  probes share the queue: W = the probe's own deq_qdepth at its egress_ts
#   prio  probes bypass it:       W = last_data_qdepth at last_data_ts
# (In fifo the last_data registers go stale once data stops leaving, while the
# queue still holds probes, so they are not used there.)
#
# Clocks: switch timestamps are u32 microseconds since the switch started. The
# collector clock is CLOCK_MONOTONIC (send_ns at the sender, ktime_ns at the
# sink). offset = collector clock - switch clock is bounded per switch and run:
#   max(send_ns - ingress_ts)  <=  offset  <=  min(ktime_ns - egress_ts)
# because a probe enters the switch after it is sent and reaches the sink after
# it leaves the switch.
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from analyze import label_bursts  # noqa: E402

U32 = 1 << 32
GRID_US = 2000
Q, K, MERGE = 20, 5, 50             # packets; 10 ms and 100 ms on the 2 ms grid


def _i64(x):
    return np.asarray(x, dtype=np.int64)


def unwrap_u32(x):
    """u32 values that only move forward in time -> int64 without the wrap."""
    x = _i64(x)
    return x + U32 * np.concatenate(([0], np.cumsum(np.diff(x) < -(U32 // 2))))


def switch_times(g):
    """Unwrapped switch-clock times in us for hop rows sorted by probe_seq:
    (egress, ingress, last_data). ingress and last_data precede the same
    probe's egress by less than 2^32 us, so they are placed relative to it."""
    raw = _i64(g['egress_ts_us'])
    eg = unwrap_u32(raw)
    ing = eg - (raw - _i64(g['ingress_ts_us'])) % U32
    ld = eg - (raw - _i64(g['last_data_ts_us'])) % U32
    return eg, ing, ld


def offset_bounds(g):
    """(lo, hi) in ns for offset = collector clock - switch clock."""
    eg, ing, _ = switch_times(g)
    lo = int((_i64(g['send_ns']) - 1000 * ing).max())
    hi = int((_i64(g['ktime_ns']) - 1000 * eg).min())
    return lo, hi


def mode_of(g):
    """'prio' if every probe took the priority queue (flags bit 0), 'fifo' if none did."""
    f = _i64(g['flags']) & 1
    if f.all():
        return 'prio'
    if not f.any():
        return 'fifo'
    raise ValueError('mixed queues in one run: %d of %d probes in the priority queue'
                     % (int(f.sum()), len(f)))


def backlog_samples(g, mode):
    """(t_us, W): what is known of the data queue's backlog, on the switch clock."""
    eg, _, ld = switch_times(g)
    if mode == 'fifo':
        return eg, _i64(g['qdepth'])
    t, first = np.unique(ld, return_index=True)     # many probes read one register state
    return t, _i64(g['last_data_qdepth'])[first]


def truth(g, mode=None):
    """Ground truth for one run from s1's hop rows (sorted by probe_seq).
    The grid runs from the first to the last probe's egress; each grid point
    takes the latest backlog sample at or before it."""
    mode = mode or mode_of(g)
    eg = switch_times(g)[0]
    t, w = backlog_samples(g, mode)
    grid = np.arange(eg[0], eg[-1] + 1, GRID_US)
    i = np.searchsorted(t, grid, side='right') - 1
    W = np.where(i >= 0, w[np.maximum(i, 0)], 0)
    in_burst, onsets, ends = label_bursts(W, Q, K, MERGE)
    return {'mode': mode, 'grid_us': grid, 'W': W, 'in_burst': in_burst,
            'onsets_us': grid[onsets], 'ends_us': grid[0] + GRID_US * ends}


def matched_pairs(a, b, tol):
    """One-to-one pairs (i, j) with |a[i] - b[j]| <= tol; a, b ascending."""
    i = j = 0
    pairs = []
    while i < len(a) and j < len(b):
        d = a[i] - b[j]
        if abs(d) <= tol:
            pairs.append((i, j))
            i, j = i + 1, j + 1
        elif d < 0:
            i += 1
        else:
            j += 1
    return pairs


def match_onsets(a, b, tol):
    """Number of one-to-one pairs (x in a, y in b) with |x - y| <= tol; a, b ascending."""
    return len(matched_pairs(a, b, tol))
