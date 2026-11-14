#!/usr/bin/env python3
# Milestone 3, Phase D: the single evaluation on the test runs.
#   .venv/bin/python analysis/ml/evaluate_test.py
# Reads analysis/ml/frozen.json, which must be committed and unmodified,
# retrains every frozen model on all training runs and scores the test runs
# with the frozen thresholds. Nothing is chosen here. The script refuses to run
# when data/m3-test.json already exists; --force is for reproducing the result
# from a clean checkout, not for trying again after a change.
# Output: data/m3-test.json (rows for all bursts and for stall-free bursts, PR
# curves, lead-after-lag samples) and data/m3-test.csv (the rows).
import argparse
import json
import os
import subprocess
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import metrics as M  # noqa: E402
import models  # noqa: E402
from cv import LABEL, log, print_table, windows  # noqa: E402
from features import (FEATURE_NAMES, HORIZONS, K, MERGE, Q, horizon_target, load_part,  # noqa: E402
                      stack, unstack)

FROZEN = os.path.join(HERE, 'frozen.json')
OUT = 'data/m3-test'


def git(*args):
    return subprocess.run(('git',) + args, capture_output=True, text=True, check=True).stdout.strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--force', action='store_true', help='run although %s.json exists' % OUT)
    a = ap.parse_args()
    if os.path.exists(OUT + '.json') and not a.force:
        sys.exit('%s.json exists: the test runs have been evaluated. Not running again.' % OUT)
    rel = os.path.relpath(FROZEN)
    if not git('ls-files', rel) or git('status', '--porcelain', rel):
        sys.exit('%s must be committed and unmodified before the test evaluation' % rel)
    with open(FROZEN) as f:
        frozen = json.load(f)
    assert frozen['features'] == list(FEATURE_NAMES), 'feature list differs from frozen.json'
    assert frozen['labels'] == {'Q': Q, 'k': K, 'merge': MERGE, 'hop': 's1'}
    assert frozen['horizons'] == list(HORIZONS)
    assert frozen['baselines'] == {'threshold': {'thr': M.THR}, 'ewma_slope': {'alpha': M.ALPHA}}

    train = load_part('train')
    Xtr, _, ytr = stack(train)
    wtr = windows(train)
    del train
    test = load_part('test')
    Xte, _, _ = stack(test)
    wte = windows(test)
    for r in test:
        del r['X']
    log('%d test runs, %d out-of-burst rows, %d bursts' % (
        len(test), len(Xte), sum(len(r['onsets']) for r in test)))

    rows, curves, leads, seconds = [], {}, {}, {}

    def add(model, h, alarms, extra):
        positives = sum(int(horizon_target(r['onsets'], len(r['q']), h)[~r['in_burst']].sum())
                        for r in test)
        for subset, sf in (('all', False), ('stall_free', True)):
            m = M.evaluate(test, alarms, h, stall_free=sf, keep_leads=not sf)
            if not sf:
                leads.setdefault(model, {})[str(h)] = m.pop('lead_after_lag')
                # Sample-level recall, to place the operating point on the PR curve.
                m['sample_recall'] = m['tp_alarms'] / positives
            rows.append(dict({'model': model, 'h': h, 'subset': subset}, **extra, **m))

    for h in HORIZONS:
        for b in M.BASELINES:
            add(b, h, [M.baseline_alarms(r, h)[b] for r in test], {'pr_auc': None, 'threshold': None})

    scores = {}                                         # (model, h) -> pooled test scores
    for name in ('logreg', 'lgbm'):
        if name not in frozen['models']:
            continue
        t = time.time()
        for h in HORIZONS:
            cfg = frozen['models'][name][str(h)]
            scores[name, h] = models.predict(name, models.fit(name, Xtr, ytr[h], cfg), Xte)
        seconds[name] = time.time() - t
        log('%s retrained on all training runs, %.0f s' % (name, seconds[name]))
    if 'gru' in frozen['models']:
        import gru
        t = time.time()
        cfg = frozen['models']['gru'][str(HORIZONS[0])]
        net, _, _ = gru.fit(wtr, np.column_stack([ytr[h] for h in HORIZONS]),
                            np.arange(len(Xtr)), cfg)
        p = gru.predict(net, wte, np.arange(len(Xte)))
        for j, h in enumerate(HORIZONS):
            scores['gru', h] = p[:, j]
        seconds['gru'] = time.time() - t
        log('gru retrained on all training runs, %.0f s' % seconds['gru'])

    for name in frozen['models']:
        curves[name] = {}
        for h in HORIZONS:
            thr = frozen['models'][name][str(h)]['threshold']
            s = unstack(test, scores[name, h])
            add(name, h, [np.nan_to_num(x, nan=-np.inf) >= thr for x in s],
                {'pr_auc': M.sample_pr_auc(test, s, h), 'threshold': thr})
            curves[name][str(h)] = M.pr_curve(test, s, h)

    out = {'part': 'test', 'runs': [r['name'] for r in test],
           'frozen_commit': git('log', '-1', '--format=%H', '--', rel),
           'horizons': list(HORIZONS), 'retrain_seconds': seconds,
           'rows': rows, 'pr_curves': curves, 'lead_after_lag_samples': leads}
    with open(OUT + '.json', 'w') as f:
        json.dump(out, f, indent=1)
    flat = [{k: v for k, v in r.items() if k != 'by_required_lead'} for r in rows]
    for r, fl in zip(rows, flat):
        for L, v in r['by_required_lead'].items():
            fl['precision_L%s' % L], fl['recall_L%s' % L] = v['precision'], v['recall']
    pd.DataFrame(flat).to_csv(OUT + '.csv', index=False)
    for subset in ('all', 'stall_free'):
        print('\nTest runs, %s bursts' % subset.replace('_', '-'))
        print_table([r for r in rows if r['subset'] == subset])
    log('wrote %s.json and %s.csv' % (OUT, OUT))


if __name__ == '__main__':
    main()
