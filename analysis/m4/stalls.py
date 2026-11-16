#!/usr/bin/env python3
# Milestone 4 stall report (SPEC.md, dated note "stall report"): stall time per
# transport in the kept runs, defined the same way in both. Reporting only; it
# changes no result.
#   .venv/bin/python analysis/m4/stalls.py [--split data/m4-split.json] [--part train]
#       [--out data/m4-stalls-train.json]
# --part test is refused until analysis/m4/frozen.json is committed.
#
# A stall is a gap in s1's departures while its queue holds a probe. For
# consecutive received probes i, j (send order) at s1:
#   gap       = egress time of j - egress time of i
#   held      = min(gap, j's own queueing delay): the part of the gap that j
#               spent waiting in s1's queue
#   explained = the time s1's pacing needs for what it served from the probes'
#               queue in between: (data packets counted by arr_cnt between i and
#               j + the probes from i to j) / SHAPE_RATE in fifo; 0 in prio,
#               where the priority queue has no rate limit. Missing probes count
#               as served, which can only make a fifo stall smaller.
# A stall is held - explained >= 4 ms (Milestone 2's limit); the stall time of a
# run is the sum of held - explained over its stalls.
# Not seen: a stall after s1's dequeue (s1's output, s2, the sink) and, while
# the fifo queue is backlogged, a stall before s1.
import argparse
import json
import os
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, '..'))
import cells as C  # noqa: E402
from check_csv import read_kv  # noqa: E402
from truth import U32, mode_of, unwrap_u32  # noqa: E402

STALL_MS = 4.0
MODES = ('fifo', 'prio')
FROZEN = os.path.join(HERE, 'frozen.json')


def unexplained_ms(g, mode, shape_pps):
    """held - explained in ms for every received probe after the first."""
    eg = unwrap_u32(g['egress_ts_us'])
    gap = np.diff(eg).astype(float)
    held = np.minimum(gap, g['qtime_us'].to_numpy(dtype=float)[1:])
    if mode == 'fifo':
        data = (np.diff(g['arr_cnt'].to_numpy(dtype=np.int64)) % U32).astype(float)
        probes = np.diff(g['probe_seq'].to_numpy(dtype=np.int64)).astype(float)
        held = held - (data + probes) * 1e6 / shape_pps
    return held / 1e3


def stalls(g, mode, shape_pps, limit_ms=STALL_MS):
    """Stall time, number of stalls, the longest one and the recorded time of a run (ms)."""
    x = unexplained_ms(g, mode, shape_pps)
    hit = x >= limit_ms
    eg = unwrap_u32(g['egress_ts_us'])
    return {'stall_ms': float(x[hit].sum()), 'stalls': int(hit.sum()),
            'longest_ms': float(x[hit].max()) if hit.any() else 0.0,
            'recorded_ms': float(eg[-1] - eg[0]) / 1e3}


def run_stalls(prefix):
    g = C.s1_rows(prefix + '.csv')
    run = read_kv(prefix + '.run')
    mode = mode_of(g)
    return dict(stalls(g, mode, float(run['shape_rate'])), run=os.path.basename(prefix), mode=mode,
                seed=int(run['seed']))


def summary(rows):
    """Per transport: runs, stall time, share of the recorded time, stalls."""
    out = {}
    for mode in MODES:
        x = [r for r in rows if r['mode'] == mode]
        if x:
            ms, rec = sum(r['stall_ms'] for r in x), sum(r['recorded_ms'] for r in x)
            out[mode] = {'runs': len(x), 'stall_ms': ms, 'share': ms / rec,
                         'stalls': sum(r['stalls'] for r in x),
                         'longest_ms': max(r['longest_ms'] for r in x),
                         'median_run_ms': float(np.median([r['stall_ms'] for r in x]))}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--split', default='data/m4-split.json')
    ap.add_argument('--part', choices=['train', 'test'], default='train')
    ap.add_argument('--out')
    a = ap.parse_args()
    if a.part == 'test':
        rel = os.path.relpath(FROZEN)
        git = lambda *x: subprocess.run(('git',) + x, capture_output=True, text=True).stdout.strip()
        if not git('ls-files', rel) or git('status', '--porcelain', rel):
            sys.exit('%s must be committed before any test seed is read' % rel)

    sp = json.load(open(a.split))
    rows = [run_stalls('%s%03d' % (sp['prefixes'][m], s)) for s in sp[a.part] for m in MODES]
    res = {'part': a.part, 'limit_ms': STALL_MS, 'by_mode': summary(rows), 'runs': rows}
    out = a.out or 'data/m4-stalls-%s.json' % a.part
    with open(out, 'w') as f:
        json.dump(res, f, indent=1)

    print('%s seeds, stall = %g ms or more of a probe\'s wait in s1\'s queue that pacing does not explain' % (
        a.part, STALL_MS))
    print('%4s  %s' % ('seed', '   '.join('%s: stall ms  stalls  longest' % m for m in MODES)))
    by = {(r['seed'], r['mode']): r for r in rows}
    for s in sp[a.part]:
        print('%4d  %s' % (s, '   '.join('%14.1f  %6d  %7.1f' % (
            by[s, m]['stall_ms'], by[s, m]['stalls'], by[s, m]['longest_ms']) for m in MODES)))
    for m, v in res['by_mode'].items():
        print('%s: %d runs, %.0f ms stalled in all = %.3f%% of the recorded time, %d stalls, longest %.1f ms, '
              'median run %.1f ms' % (m, v['runs'], v['stall_ms'], 100 * v['share'], v['stalls'],
                                      v['longest_ms'], v['median_run_ms']))
    print('wrote %s' % out)


if __name__ == '__main__':
    main()
