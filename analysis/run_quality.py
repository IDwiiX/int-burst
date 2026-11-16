#!/usr/bin/env python3
# Per-run quality of a split dataset: stall share, sender lateness, and measured
# vs fluid-predicted bursts.
#   .venv/bin/python analysis/run_quality.py [--split data/split.json]
#       [--fluid data/fluid/m2-dataset-40x90s.csv] [--csv data/m2-runs.csv]
#       [--tex report/run_quality.tex]
# Runs are those in split.json (train, test and excluded). Per run:
#   stall_lo     share of s1 samples flagged by analyze.flag_stalls (hop 0)
#                with the first rule: a lower estimate
#   stall        the same with the probes lost behind a gap (--stall-after,
#                correction of 2026-11-16): an upper estimate, since ordinary
#                full-queue drops after a small stall are flagged too
#   bursts       analyze.label_bursts on s1's qdepth (Q, k, merge)
#   predicted    fluid.py's burst count for the run's seed (from <run>.run)
#   edge_p99_ms, late_max_ms   background sender (.bsent): ON/OFF edge error
#                p99, and the most any packet was sent after its planned time
#   probe_late   probes sent more than one period late (.sent)
#   late         edge_p99_ms > --late-ms (1 ms, step 2's acceptance limit)
# Labels come from the measured qdepth, so late runs are listed, not dropped.
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from analyze import flag_stalls, label_bursts, load_series, nominal_period_ms  # noqa: E402
from check_csv import read_kv  # noqa: E402

# The whole tabular is generated: an \input between rows of a tabular breaks the rules.
TEX_HEAD = r"""\begin{tabular}{@{}lcrrrrrrr@{}}
\toprule
Run & Part & \multicolumn{2}{c}{Stall (\%)} & Edge p99 & Max late & Probe & \multicolumn{2}{c}{Bursts} \\
 & & low & up & (ms) & (ms) & late & meas. & pred. \\
\midrule
"""
TEX_TAIL = '\\bottomrule\n\\end{tabular}\n'
SIDE_TAG = {'train': 'tr', 'test': 'te', 'excluded': 'ex'}


def is_late(bsent, limit_ms=1.0):
    return float(bsent['edge_err_us_p99']) > limit_ms * 1000.0


def side_summary(rows):
    """Per usable side (train/test): runs, late runs, bursts, predicted, mean stall
    share by the first rule (stall_lo) and by the corrected one (stall)."""
    out = {}
    for side in ('train', 'test'):
        x = [r for r in rows if r['side'] == side]
        if x:
            out[side] = dict(runs=len(x), late=sum(r['late'] for r in x),
                             bursts=sum(r['bursts'] for r in x),
                             predicted=sum(r['predicted'] for r in x),
                             stall_lo=sum(r['stall_lo'] for r in x) / len(x),
                             stall=sum(r['stall'] for r in x) / len(x))
    return out


def tex_rows(rows):
    """One LaTeX table row per run; a dagger marks late runs, stall in percent
    (first rule, corrected rule)."""
    return ['%s%s & %s & %.2f & %.2f & %.2f & %.1f & %d & %d & %d'
            % (r['run'], r'$^\dagger$' if r['late'] else '', SIDE_TAG[r['side']], 100 * r['stall_lo'], 100 * r['stall'],
               r['edge_p99_ms'], r['late_max_ms'], r['probe_late'], r['bursts'], r['predicted'])
            for r in rows]


def run_row(prefix, side, fluid, a):
    s, _ = load_series(pd.read_csv(prefix + '.csv'), 0)
    _, onsets, _ = label_bursts(s['qdepth'].to_numpy(), a.Q, a.k, a.merge)
    kt, filled, period = s['ktime_ns'].to_numpy(), s['filled'].to_numpy(), nominal_period_ms(prefix + '.csv')
    _, stall_lo = flag_stalls(kt, filled, period, a.stall_ms)
    _, stall = flag_stalls(kt, filled, period, a.stall_ms, a.stall_after)
    b = read_kv(prefix + '.bsent')
    seed = int(read_kv(prefix + '.run')['seed'])
    return dict(run=os.path.basename(prefix), side=side, seed=seed, stall_lo=float(np.mean(stall_lo)),
                stall=float(np.mean(stall)),
                edge_p99_ms=float(b['edge_err_us_p99']) / 1e3,
                late_max_ms=float(b['lateness_us_max']) / 1e3,
                probe_late=int(read_kv(prefix + '.sent')['late']),
                bursts=len(onsets), predicted=int(fluid.loc[seed, 'bursts']),
                late=is_late(b, a.late_ms))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--split', default='data/split.json')
    ap.add_argument('--fluid', default='data/fluid/m2-dataset-40x90s.csv')
    ap.add_argument('--csv', default='data/m2-runs.csv')
    ap.add_argument('--tex', default='report/run_quality.tex')
    ap.add_argument('--Q', type=int, default=20)
    ap.add_argument('--k', type=int, default=5)
    ap.add_argument('--merge', type=int, default=50)
    ap.add_argument('--stall-ms', type=float, default=4.0)
    ap.add_argument('--stall-after', type=int, default=64,
                    help='also flag probes lost behind a gap (analyze.flag_stalls after_gap; 0 = the first rule)')
    ap.add_argument('--late-ms', type=float, default=1.0)
    a = ap.parse_args()

    sp = json.load(open(a.split))
    fluid = pd.read_csv(a.fluid, comment='#').set_index('seed')
    sides = [(p, s) for s in ('train', 'test') for p in sp[s]] + [(p, 'excluded') for p in sp['excluded']]
    rows = sorted((run_row(p, s, fluid, a) for p, s in sides), key=lambda r: r['run'])

    pd.DataFrame(rows).to_csv(a.csv, index=False, float_format='%.5g')
    with open(a.tex, 'w') as f:
        f.write('%% generated by analysis/run_quality.py from %s; do not edit\n' % a.split)
        f.write(TEX_HEAD + '\\\\\n'.join(tex_rows(rows)) + '\\\\\n' + TEX_TAIL)
    for side, v in side_summary(rows).items():
        print('%-5s %2d runs, %2d late (%.0f%%), stall %.2f-%.2f%%, bursts %d vs predicted %d (x%.2f)'
              % (side, v['runs'], v['late'], 100 * v['late'] / v['runs'], 100 * v['stall_lo'], 100 * v['stall'],
                 v['bursts'], v['predicted'], v['bursts'] / v['predicted']))
    for side, label in (('on time', False), ('late', True)):
        x = [r for r in rows if r['side'] != 'excluded' and r['late'] == label]
        if len(x) > 1:
            m, p = np.array([r['bursts'] for r in x]), np.array([r['predicted'] for r in x])
            print('%-7s %2d runs: bursts x%.2f of predicted, correlation %.2f, stall %.2f-%.2f%%'
                  % (side, len(x), m.sum() / p.sum(), np.corrcoef(m, p)[0, 1],
                     100 * np.mean([r['stall_lo'] for r in x]), 100 * np.mean([r['stall'] for r in x])))
    print('wrote %s, %s' % (a.csv, a.tex))


if __name__ == '__main__':
    main()
