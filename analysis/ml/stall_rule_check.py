#!/usr/bin/env python3
# Does the corrected Milestone 2 stall rule (analyze.flag_stalls, after_gap=64;
# SPEC.md, "Correction to the Milestone 2 stall rule") move Milestone 3's
# stall-free results? Milestone 3 keeps the first rule and its recorded
# results (data/m3-cv.json, data/m3-test.json) are not rewritten. This only
# scores the same frozen predictors' alarms twice, once with each flag.
#   .venv/bin/python analysis/ml/stall_rule_check.py [--parts train,test] [--no-gru]
# Not part of the Milestone 3 protocol. Output: data/m3-stall-rule.json, .txt.
import argparse
import json
import os
import sys
from types import SimpleNamespace

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, '..'))
from analyze import load_run  # noqa: E402

OUT = 'data/m3-stall-rule'
AFTER_GAP = 64
KEYS = ('bursts', 'recall', 'precision', 'f1')


def corrected_flag(prefix):
    """The corrected stall flag of one Milestone 2/3 run, per sample."""
    from features import K, MERGE, Q, STALL_MS
    a = SimpleNamespace(hop=0, Q=Q, k=K, merge=MERGE, period_ms=None, stall_ms=STALL_MS,
                        stall_after=AFTER_GAP)
    return load_run(prefix + '.csv', a)['stall']


def both_rules(runs, alarms, h, flags, evaluate):
    """Stall-free metrics of one predictor with the runs' own flag ('first')
    and with flags, one array per run ('corrected')."""
    first = evaluate(runs, alarms, h, stall_free=True)
    swapped = [dict(r, stall=f) for r, f in zip(runs, flags)]
    corrected = evaluate(swapped, alarms, h, stall_free=True)
    return {'first': {k: first[k] for k in KEYS}, 'corrected': {k: corrected[k] for k in KEYS}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--parts', default='train,test')
    ap.add_argument('--no-gru', action='store_true')
    a = ap.parse_args()
    import metrics as M
    from cv import LABEL
    from deadline_check import frozen_scores, log
    from features import HORIZONS
    with open(os.path.join(HERE, 'frozen.json')) as f:
        frozen = json.load(f)
    names = [m for m in frozen['models'] if not (a.no_gru and m == 'gru')]
    train, test, scores = frozen_scores(a.parts, names, frozen)
    out = {'note': 'not part of the Milestone 3 protocol; recorded results unchanged',
           'after_gap': AFTER_GAP, 'parts': {}}
    lines = ['Milestone 3 stall-free results with the first stall rule and with the corrected one',
             '(analysis/ml/stall_rule_check.py; the recorded Milestone 3 results keep the first rule)']
    recorded = {'train': None, 'test': 'data/m3-test.json'}
    for part, runs in (('train', train), ('test', test)):
        if part not in a.parts:
            continue
        for r in runs:
            r.pop('X', None)
        flags = [corrected_flag(r['name']) for r in runs]
        rec = {}
        if recorded[part]:
            with open(recorded[part]) as f:
                rec = {(x['model'], x['h']): x for x in json.load(f)['rows'] if x['subset'] == 'stall_free'}
        rows = []
        for h in HORIZONS:
            for model in list(M.BASELINES) + names:
                if model in M.BASELINES:
                    alarms = [M.baseline_alarms(r, h)[model] for r in runs]
                else:
                    thr = frozen['models'][model][str(h)]['threshold']
                    alarms = [np.nan_to_num(s, nan=-np.inf) >= thr for s in scores[part, model, h]]
                e = both_rules(runs, alarms, h, flags, M.evaluate)
                want = rec.get((model, h))
                e.update(model=model, h=h, reproduces_recorded=None if want is None else bool(
                    e['first']['bursts'] == want['bursts'] and abs(e['first']['recall'] - want['recall']) < 5e-4
                    and abs(e['first']['f1'] - want['f1']) < 5e-4))
                rows.append(e)
        out['parts'][part] = rows
        what = 'out-of-fold scores of the cross-validation' if part == 'train' else 'models fitted on all training runs'
        lines += ['', '%s runs (%d), %s' % (part, len(runs), what),
                  '%-10s %3s | %7s %7s | %7s %7s %8s | %7s %7s %8s' % (
                      'predictor', 'h', 'bursts', 'bursts', 'recall', 'recall', 'change', 'F1', 'F1', 'change'),
                  '%-10s %3s | %7s %7s | %7s %7s %8s | %7s %7s %8s' % (
                      '', '', 'first', 'corr.', 'first', 'corr.', '', 'first', 'corr.', '')]
        for e in rows:
            f, c = e['first'], e['corrected']
            lines.append('%-10s %3d | %7d %7d | %7.4f %7.4f %+8.4f | %7.4f %7.4f %+8.4f%s' % (
                LABEL[e['model']], e['h'], f['bursts'], c['bursts'], f['recall'], c['recall'],
                c['recall'] - f['recall'], f['f1'], c['f1'], c['f1'] - f['f1'],
                '' if e['reproduces_recorded'] in (None, True) else '   (first-rule row differs from the recorded one)'))
        d = [abs(e['corrected'][k] - e['first'][k]) for e in rows for k in ('recall',)]
        d2 = [abs(e['corrected']['f1'] - e['first']['f1']) for e in rows]
        lines.append('largest change: recall %.4f, F1 %.4f' % (max(d), max(d2)))
    with open(OUT + '.json', 'w') as fh:
        json.dump(out, fh, indent=1)
    with open(OUT + '.txt', 'w') as fh:
        fh.write('\n'.join(lines) + '\n')
    print('\n'.join(lines))
    log('wrote %s.json, .txt' % OUT)


if __name__ == '__main__':
    main()
