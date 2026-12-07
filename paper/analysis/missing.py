#!/usr/bin/env python3
# Paper, Phase 1, item 5 (paper/ANALYSIS_PLAN.md): lost probes dropped instead
# of carried forward. Exploratory; changes no registered verdict.
#   .venv/bin/python paper/analysis/missing.py      # paper/results/missing.json
# Registered (cells.fill): a lost probe holds the previous probe's values, so
# lags, EWMAs and rolling windows count it as a sample; it raises no alarm.
# Here each cell's features (and baseline forecasts) are built on the received
# probes only; scores are put back at the received samples, and lost samples
# still raise no alarm. Frozen models and thresholds, the registered in-hand
# scorer, LightGBM. Contrasts, per-seed F1 differences with both intervals,
# both bounds and horizons, next to the registered ones:
#   P1 PQ - FQ and P2 FA - FQ on Campaign A; P5 FA-egress - FQ and
#   FA-egress - FA on Campaign B.
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as K  # noqa: E402
from common import C, CV, F, S, X  # noqa: E402

CONTRASTS = {'A': {'P1 PQ-FQ': 'PQ-FQ', 'P2 FA-FQ': 'FA-FQ'},
             'B': {'P5 FAe-FQ': 'FAe-FQ', 'FAe-FA': 'FAe-FA'}}
# The registered rule of each contrast, applied as an exploratory check.
RULES = {'P1 PQ-FQ': ('within', S.MARGIN), 'P2 FA-FQ': ('below', 0.0), 'P5 FAe-FQ': ('noninferior', S.MARGIN)}
PRED = S.PRIMARY


def compress(run):
    """The run's signals at its received samples only."""
    k = run['recv_s']
    return {name: v[k] for name, v in run['sig'].items()}


def features_dropped(run, side):
    """Feature rows of the received samples, built on the received probes only."""
    return C.features(compress(run), side)[0]


def alarms_dropped(run, side, h, pred, threshold, holt, booster=None):
    """freeze.alarms with lost probes dropped: one value per sample, False at
    lost samples."""
    k = run['recv_s']
    out = np.zeros(run['n'], dtype=bool)
    if pred == 'lgbm':
        import models
        out[k] = models.lgbm_predict(booster, features_dropped(run, side)) >= threshold
        return out
    f, up = CV.baseline_forecasts([{'sig': compress(run)}], side, h, holt)[pred][0]
    out[k] = (f >= threshold) & up
    return out


def loss(run, bound='lo'):
    """Probes lost, and how many of them were due inside a burst (nominal send
    time between an onset and its end, this bound)."""
    lost = ~run['recv_s']
    t = np.arange(run['n']) * run['period_ms']
    on, end = run['onsets_ms'][bound], run['ends_ms'][bound]
    i = np.searchsorted(on, t, side='right') - 1
    inside = (i >= 0) & (t < end[np.maximum(i, 0)]) if len(on) else np.zeros(run['n'], bool)
    return {'sent': int(run['n']), 'lost': int(lost.sum()), 'lost_in_burst': int((lost & inside).sum())}


def per_seed_f1(views, alarms, h, b):
    return {str(v['seed']): S.f1_at(C.score(v, al, h, b)) for v, al in zip(views, alarms)}


def campaign(name, thr, boosters, holt):
    camp = S.CAMPAIGNS[name]
    prefixes, seeds = K.m5(name)
    data = S.load_data(prefixes, seeds, camp['egress_from'], camp['changed'])
    views = {m: [X.on_hand_clock(r) for r, _ in data[m]] for m in data}
    f1 = {'carried': {}, 'dropped': {}}
    losses = {}
    for cell, (mode, side) in camp['cells'].items():
        losses[cell] = [loss(r) for r, _ in data[mode]]
        for h in K.HORIZONS:
            t, bst = thr[cell][str(h)][PRED]['threshold'], boosters[cell][h]
            al = {'carried': [F.alarms(v, side, h, PRED, t, holt, bst) for v in views[mode]],
                  'dropped': [alarms_dropped(v, side, h, PRED, t, holt, bst) for v in views[mode]]}
            for how in al:
                for b in C.BOUNDS:
                    f1[how][cell, h, b] = per_seed_f1(views[mode], al[how], h, b)
        K.log('campaign %s: %s scored' % (name, cell))
    return seeds, f1, losses


def main():
    thr, boosters, files = S.load_frozen([F.OUT, K.FE.OUT])
    holt = CV.holt_parameters()
    reg = {c: K.load_json(K.M5_RESULT[c]) for c in 'AB'}
    out = dict(K.provenance('paper/analysis/missing.py', list(files) + list(K.M5_RESULT.values()) +
                            ['data/m5-*.csv', 'data/m5b-*.csv']),
               predictor=PRED, contrasts={}, loss={}, reproduction={})
    for name in 'AB':
        seeds, f1, losses = campaign(name, thr, boosters, holt)
        out['loss'][name] = {cell: {'sent': sum(x['sent'] for x in ls), 'lost': sum(x['lost'] for x in ls),
                                    'lost_in_burst': sum(x['lost_in_burst'] for x in ls),
                                    'max_share_per_run': max(x['lost'] / x['sent'] for x in ls)}
                             for cell, ls in losses.items()}
        # The carried-forward F1 must be the registered one.
        bad = 0
        for (cell, h, b), by in f1['carried'].items():
            regf = reg[name]['result']['settings'][S.BOUND_SETTING[b]][str(h)]['f1'][cell]
            bad += sum(abs((by[s] or 0) - (regf[s] or 0)) > 1e-12 for s in by)
        out['reproduction'][name] = {'carried_equals_registered': bad == 0}
        for label, con in CONTRASTS[name].items():
            terms = S.CONTRASTS[con]
            for h in K.HORIZONS:
                for b in C.BOUNDS:
                    row = {}
                    for how in ('carried', 'dropped'):
                        d = {s: (None if any(f1[how][c, h, b][s] is None for c, _ in terms)
                                 else sum(k * f1[how][c, h, b][s] for c, k in terms)) for s in map(str, seeds)}
                        iv = S.intervals(d)
                        row[how] = {k: iv[k] for k in ('n', 'mean', 'boot', 't')}
                        if label in RULES:
                            row[how]['holds'] = S.holds(iv, RULES[label])
                    row['shift'] = row['dropped']['mean'] - row['carried']['mean']
                    key = '%s h=%d %s' % (label, h, b)
                    out['contrasts'][key] = row
                    K.log('%-12s %+.4f -> %+.4f (shift %+.4f)' % (key, row['carried']['mean'], row['dropped']['mean'],
                                                                  row['shift']))
    out['max_abs_shift'] = max(abs(v['shift']) for v in out['contrasts'].values())
    K.write_result('missing', out)


if __name__ == '__main__':
    main()
