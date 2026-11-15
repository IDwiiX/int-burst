#!/usr/bin/env python3
# Milestone 4, Phase 1: Holt's linear method next to EWMA+slope on the
# Milestone 2 training runs. Nothing here reads the test runs.
#   .venv/bin/python analysis/m4/holt_cv.py [--split data/split.json] [--out data/m4-holt-cv.json]
# Labels (Q = 20, k = 5, merge = 50), the alarm rule (h-step forecast >= Q with a
# rising trend) and the scorer (telemetry_lag.lag_score, lag = the probe's own
# queueing delay at s1) are those of Milestones 2 and 3.
# Holt's (alpha, beta) are chosen per horizon by cross-validation grouped by run:
# picked on four folds to maximise pooled lag-adjusted F1, scored on the fifth,
# and the held-out counts of all five folds are pooled. The same is done with
# send-index F1 as the criterion, for comparison. EWMA+slope keeps alpha = 0.2
# and has nothing to fit, so its numbers are pooled over all training runs.
import argparse
import itertools
import json
import os
import sys

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..'))
from analyze import ewma_alarms, holt, label_bursts, load_series, nominal_period_ms  # noqa: E402
from telemetry_lag import alarm_episodes, lag_report, lag_score  # noqa: E402

Q, K, MERGE = 20, 5, 50
HORIZONS = (5, 10, 25)
ALPHAS = (0.1, 0.2, 0.3, 0.5, 0.7, 0.9)
BETAS = (0.05, 0.1, 0.2, 0.3, 0.5)
EWMA_ALPHA = 0.2
N_FOLDS = 5
EPISODE_GAP = 50                # samples: alarm samples < 100 ms apart are one episode
CRITERIA = ('lag_f1', 'f1')


def load(prefix):
    s, _ = load_series(pd.read_csv(prefix + '.csv'), 0)
    q = s['qdepth'].to_numpy()
    period = nominal_period_ms(prefix + '.csv')
    in_burst, onsets, _ = label_bursts(q, Q, K, MERGE)
    return {'name': prefix, 'q': q, 'qt': s['qtime_us'].to_numpy() / (1000.0 * period),
            'in_burst': in_burst, 'onsets': onsets, 'period_ms': period}


def counts(run, alarm, h):
    at = np.flatnonzero(alarm & ~run['in_burst'])
    return dict(lag_score(at, run['qt'][at], run['onsets'], h),
                episodes=alarm_episodes(at, EPISODE_GAP))


def report(cs, runs):
    period = runs[0]['period_ms']
    r = lag_report(cs, unit_ms=period)
    minutes = sum(len(x['q']) for x in runs) * period / 60000.0
    r['alarms_per_min'] = r['alarms'] / minutes             # alarm samples
    r['episodes'] = sum(c['episodes'] for c in cs)
    r['episodes_per_min'] = r['episodes'] / minutes
    r['bursts_per_min'] = r['bursts'] / minutes
    return r


def value(r, key):
    return -1.0 if r[key] is None else r[key]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--split', default='data/split.json')
    ap.add_argument('--out', default='data/m4-holt-cv.json')
    a = ap.parse_args()

    runs = [load(p) for p in json.load(open(a.split))['train']]
    assert len({r['period_ms'] for r in runs}) == 1
    grid = list(itertools.product(ALPHAS, BETAS))
    # c[h][g][i]: counts of grid point g on run i.
    c = {h: [[None] * len(runs) for _ in grid] for h in HORIZONS}
    for i, r in enumerate(runs):
        for g, (al, be) in enumerate(grid):
            level, trend = holt(r['q'], al, be)
            for h in HORIZONS:
                c[h][g][i] = counts(r, (level + h * trend >= Q) & (trend > 0), h)
        print('\r%d/%d runs' % (i + 1, len(runs)), end='', file=sys.stderr, flush=True)
    print(file=sys.stderr)

    idx = np.arange(len(runs))
    folds = [(tr, va) for tr, va in GroupKFold(N_FOLDS).split(idx, groups=idx)]
    pooled = lambda h, g, ii: report([c[h][g][i] for i in ii], [runs[i] for i in ii])
    best = lambda h, ii, key: max(range(len(grid)), key=lambda g: value(pooled(h, g, ii), key))

    res = {'part': 'train', 'runs': len(runs), 'labels': {'Q': Q, 'k': K, 'merge': MERGE},
           'folds': N_FOLDS, 'grid': {'alpha': ALPHAS, 'beta': BETAS},
           'lag': 'own queueing delay at s1 (qtime), path after s1 ignored',
           'ewma_slope': {}, 'holt': {}}
    for h in HORIZONS:
        e = [counts(r, ewma_alarms(r['q'], Q, h, EWMA_ALPHA), h) for r in runs]
        res['ewma_slope'][h] = dict(report(e, runs), alpha=EWMA_ALPHA)
        res['holt'][h] = {}
        for key in CRITERIA:
            oof, picks = [], []
            for tr, va in folds:
                g = best(h, tr, key)
                picks.append(list(grid[g]))
                oof += [(c[h][g][i], runs[i]) for i in va]
            g_all = best(h, idx, key)
            res['holt'][h][key] = {
                'cv': report([x[0] for x in oof], [x[1] for x in oof]), 'fold_picks': picks,
                'chosen': {'alpha': grid[g_all][0], 'beta': grid[g_all][1]},
                'chosen_on_all_training_runs': pooled(h, g_all, idx)}
    with open(a.out, 'w') as f:
        json.dump(res, f, indent=1)

    cols = ('f1', 'lag_precision', 'lag_recall', 'lag_f1', 'in_time_share')
    f = lambda v: '   --' if v is None else '%5.3f' % v
    print('%d training runs, Q=%d; lag-adjusted: report in hand before the onset probe is sent'
          % (len(runs), Q))
    print('alarms/m counts alarm samples; episodes/m merges samples < 100 ms apart; '
          '%.1f bursts/min' % res['ewma_slope'][HORIZONS[0]]['bursts_per_min'])
    print('%-34s %3s  %5s %6s %6s %6s %7s %9s %8s %10s' % (
        'predictor', 'h', 'F1', 'lag-P', 'lag-R', 'lag-F1', 'in-time', 'lead ms', 'alarms/m',
        'episodes/m'))
    for h in HORIZONS:
        rows = [('EWMA+slope a=0.2 (nothing fitted)', res['ewma_slope'][h])]
        for key in CRITERIA:
            x = res['holt'][h][key]
            rows.append(('Holt, CV, picked on %s' % key, x['cv']))
        for name, r in rows:
            print('%-34s %3d  %s  %9.1f %8.0f %10.1f' % (
                name, h, ' '.join(' ' + f(r[k]) for k in cols),
                r['lead_after_lag_ms'].get('median', float('nan')), r['alarms_per_min'],
                r['episodes_per_min']))
        for key in CRITERIA:
            x = res['holt'][h][key]
            print('    picked on %-6s: alpha=%g beta=%g on all runs; folds %s' % (
                key, x['chosen']['alpha'], x['chosen']['beta'],
                ' '.join('(%g,%g)' % tuple(p) for p in x['fold_picks'])))
    print('wrote %s' % a.out)


if __name__ == '__main__':
    main()
