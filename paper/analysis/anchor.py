#!/usr/bin/env python3
# Paper, Phase 1, item 2 (paper/ANALYSIS_PLAN.md): the same alarms scored with
# the send-time anchor and on the in-hand clock, against h. Exploratory;
# changes no registered verdict.
#   .venv/bin/python paper/analysis/anchor.py      # paper/results/anchor.json
# Cells FQ and PQ on Milestone 4's 10 test seeds, lower bound (upper bound in
# the JSON). One alarm series per cell and predictor, the same at every h:
# Milestone 4's frozen h = 25 predictor at its frozen threshold
# (analysis/m4/frozen.json). LightGBM is refitted on the 17 training seeds
# with the frozen settings, as evaluate_m4 does. Each series is scored at
# h = 1..40 samples (2-80 ms):
#   send   the registered Milestone 4 scorer (cells.score on the run): the
#          window counts from the probe's send time, and the report must also
#          be in hand before the onset
#   hand   the in-hand clock (cells.score on explore_inhand.on_hand_clock)
# Per h: pooled precision, recall and F1, the in-time share of the predicted
# bursts (1 by construction on the in-hand clock), the ceiling
# (cells.warnable) and per-seed F1. Checked against the registered numbers:
# send at h = 25 is data/m4-test.json; hand at h = 25 is data/m4-explore.json
# ("frozen" setting).
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as K  # noqa: E402
from common import C, CV, E, X  # noqa: E402

H_FIXED = 25
HS = tuple(range(1, 41))
CELLS = {'FQ': ('fifo', 'queue'), 'PQ': ('prio', 'queue')}


def curves(runs, alarms, hs, bound='lo'):
    """{'send': [...], 'hand': [...]}: per h, the pooled metrics of the same
    alarm series under the two anchors, the ceiling and per-seed F1."""
    views = {'send': runs, 'hand': [X.on_hand_clock(r) for r in runs]}
    out = {}
    for name, rs in views.items():
        out[name] = []
        for h in hs:
            cs = [C.score(r, al, h, bound) for r, al in zip(rs, alarms)]
            rep = C.report(cs)
            war = [C.warnable(r, h, bound) for r in rs]
            out[name].append({'h': h, 'f1': rep['lag_f1'], 'precision': rep['lag_precision'],
                              'recall': rep['lag_recall'], 'in_time_share': rep['in_time_share'],
                              'predicted': rep['predicted'], 'bursts': rep['bursts'],
                              'ceiling': sum(x[0] for x in war) / sum(x[1] for x in war),
                              'f1_per_seed': {str(r['seed']): E.seed_metrics(c)['lag_f1'] for r, c in zip(rs, cs)}})
    return out


def frozen_alarms(fit, ev, cell, side, frozen):
    """{predictor: alarm series per evaluated run}: the frozen h = 25 ones."""
    out = {}
    for pred in CV.PREDICTORS:
        thr = frozen['predictors'][pred]['threshold'][cell][str(H_FIXED)]
        if pred == 'lgbm':
            out[pred] = E.lgbm_alarms(fit, ev, side, H_FIXED, frozen['predictors']['lgbm']['per_h'][str(H_FIXED)], thr)
        else:
            out[pred] = [E.baseline_alarms(r, side, pred, H_FIXED, frozen, thr) for r in ev]
    return out


def contrast(by_cell, anchor, h, pred, bound):
    """PQ - FQ per seed at one h, with both intervals."""
    f = {c: next(x for x in by_cell[c][pred][bound][anchor] if x['h'] == h)['f1_per_seed'] for c in CELLS}
    return K.S.intervals(E.minus(f['PQ'], f['FQ']))


def main():
    frozen = K.load_json('analysis/m4/frozen.json')
    (prefixes, train), (_, test) = K.m4_train(), K.m4_test()
    out = dict(K.provenance('paper/analysis/anchor.py', [
        'analysis/m4/frozen.json', 'data/m4-split.json', 'data/m4-{fifo,prio}-1xx.csv',
        'data/m4-test.json', 'data/m4-explore.json', 'paper/results/age_model.json']),
        alarms='Milestone 4 frozen h = 25 predictors at their frozen thresholds; LightGBM refitted on the 17 '
               'training seeds with the frozen settings', hs=list(HS), seeds=test, cells={}, contrasts={},
        reproduction={})
    for cell, (mode, side) in CELLS.items():
        fit, ev = K.load_runs(prefixes, train, mode), K.load_runs(prefixes, test, mode)
        K.log('%s: %d runs to fit on, %d to score' % (cell, len(fit), len(ev)))
        al = frozen_alarms(fit, ev, cell, side, frozen)
        out['cells'][cell] = {pred: {b: curves(ev, a, HS, b) for b in C.BOUNDS} for pred, a in al.items()}
        K.log('%s scored at %d horizons' % (cell, len(HS)))
    for pred in CV.PREDICTORS:
        for b in C.BOUNDS:
            for anchor in ('send', 'hand'):
                for h in (10, 25):
                    iv = contrast(out['cells'], anchor, h, pred, b)
                    out['contrasts']['%s %s %s h=%d' % (pred, b, anchor, h)] = {k: iv[k] for k in ('n', 'mean', 'boot', 't')}
    # Reproduction at h = 25: the registered send-time numbers and the
    # exploration's in-hand numbers with the same thresholds and models.
    test_json, explore = K.load_json('data/m4-test.json'), K.load_json('data/m4-explore.json')
    for cell in CELLS:
        for pred in CV.PREDICTORS:
            for b in C.BOUNDS:
                at = lambda anchor: next(x for x in out['cells'][cell][pred][b][anchor] if x['h'] == H_FIXED)['f1']
                out['reproduction']['%s %s %s' % (cell, pred, b)] = {
                    'send': at('send'), 'registered': test_json['pooled'][cell][pred][str(H_FIXED)]['own'][b]['lag_f1'],
                    'hand': at('hand'), 'explore': explore['in_hand_clock'][cell][pred][str(H_FIXED)]['frozen'][b]['f1']}
    bad = {k: v for k, v in out['reproduction'].items()
           if abs(v['send'] - v['registered']) > 1e-9 or abs(v['hand'] - v['explore']) > 1e-9}
    out['reproduction_exact'] = not bad
    if bad:
        K.log('NOT reproduced exactly: %s' % bad)
    age = K.load_json('paper/results/age_model.json')['sets']['M4 test']['modes']
    out['h_star'] = {m: age[m]['by_bound']['lo']['h_star'] for m in ('fifo', 'prio')}
    for anchor in ('send', 'hand'):
        for h in (10, 25):
            c = out['contrasts']['lgbm lo %s h=%d' % (anchor, h)]
            K.log('LightGBM PQ - FQ, %s, h=%d: %+.3f %s' % (anchor, h, c['mean'], c['t']))
    K.write_result('anchor', out)


if __name__ == '__main__':
    main()
