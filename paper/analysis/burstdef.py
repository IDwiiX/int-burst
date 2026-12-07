#!/usr/bin/env python3
# Paper, Phase 1, item 6 (paper/ANALYSIS_PLAN.md): the burst definition, one
# parameter at a time. Exploratory; changes no registered verdict.
#   .venv/bin/python paper/analysis/burstdef.py      # paper/results/burstdef.json
# Registered: Q = 20 packets, k = 5 grid points (10 ms), m = 50 grid points
# (100 ms merge gap). Settings: Q in {15, 25}, k in {3, 10}, m in {25, 100},
# and the registered one as a check. For each, every run is relabelled
# (truth.py's Q, K, MERGE), thresholds are re-chosen by the freeze's rule on
# the 27 Milestone 4 seeds (frozen folds, best pooled F1 at the lower bound)
# and Milestone 5 is scored once, in-hand clock, both bounds.
# Predictors: EWMA+slope and Holt only. A LightGBM refit is 6 fits per cell and
# horizon at about 8-20 s each (data/m5 freeze log; this session's fits):
# 6 settings x 5 cells x 2 horizons x 6 fits = 360 fits, about 80 min before
# features, over the one-hour limit of the plan.
# Contrasts with the registered rules applied as exploratory checks:
#   PQ - FQ within +-0.05 (P1), FA - FQ below 0 (P2), (FQ - FA) - (PA - PQ)
#   above 0 (P3) on Campaign A; FA-egress - FQ above -0.05 (P5) and above 0
#   (P5b), FA-egress - FA on Campaign B.
import contextlib
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as K  # noqa: E402
import truth as T  # noqa: E402
from common import C, CV, E, F, S, X  # noqa: E402

SETTINGS = [dict(name=n, Q=q, k=k, m=m) for n, q, k, m in (
    ('registered', 20, 5, 50), ('Q = 15', 15, 5, 50), ('Q = 25', 25, 5, 50), ('k = 3 (6 ms)', 20, 3, 50),
    ('k = 10 (20 ms)', 20, 10, 50), ('m = 25 (50 ms)', 20, 5, 25), ('m = 100 (200 ms)', 20, 5, 100))]
PREDS = ('ewma_slope', 'holt')
CELLS = {'A': ('FQ', 'FA', 'PQ', 'PA'), 'B': ('FQ', 'FA', 'FAe')}
CHECKS = {'A': {'P1': ('PQ-FQ', ('within', 0.05)), 'P2': ('FA-FQ', ('below', 0.0)), 'P3': ('P3', ('above', 0.0))},
          'B': {'P5': ('FAe-FQ', ('noninferior', 0.05)), 'P5b': ('FAe-FQ', ('above', 0.0)), 'FAe-FA': ('FAe-FA', None)}}


@contextlib.contextmanager
def definition(Q=20, k=5, m=50):
    """Label bursts with these parameters inside the block (truth.py reads its
    module constants at call time); restored afterwards."""
    old = (T.Q, T.K, T.MERGE)
    T.Q, T.K, T.MERGE = Q, k, m
    try:
        yield
    finally:
        T.Q, T.K, T.MERGE = old


def cell_of(name):
    return dict(CV.CELLS, FAe=(K.FE.MODE, K.FE.SIDE))[name]


def load(prefixes, seeds, egress_from):
    return {m: [X.on_hand_clock(r) for r in K.load_runs(prefixes, seeds, m, egress_from=egress_from)]
            for m in ('fifo', 'prio')}


def run_setting(st, folds, holt):
    p4, s4 = K.m4_all()
    with definition(st['Q'], st['k'], st['m']):
        m4 = load(p4, s4, None)
        m5 = {c: load(K.m5(c)[0], K.m5(c)[1], S.CAMPAIGNS[c]['egress_from']) for c in 'AB'}
    out = {'bursts': {'M4': sum(v['bursts'] for m in m4.values() for v in m),
                      **{'M5 %s' % c: {m: sum(v['bursts'] for v in m5[c][m]) for m in ('fifo', 'prio')} for c in 'AB'}},
           'thresholds': {}, 'pooled_f1': {}, 'checks': {}}
    for pred in PREDS:
        f1 = {c: {} for c in 'AB'}
        for h in K.HORIZONS:
            for cell in ('FQ', 'FA', 'PQ', 'PA', 'FAe'):
                mode, side = cell_of(cell)
                fc4 = CV.baseline_forecasts(m4[mode], side, h, holt)[pred]
                fn = lambda i, t, fc4=fc4: (fc4[i][0] >= CV.LEVELS[t]) & fc4[i][1]
                _, t_all, oof, _ = CV.cross_validate(m4[mode], fn, len(CV.LEVELS), h, folds)
                lvl = CV.LEVELS[t_all]
                out['thresholds']['%s %s h=%d' % (pred, cell, h)] = {'level': lvl, 'cv_f1': C.lag_f1(oof['lo'])}
                for c in 'AB':
                    if cell not in CELLS[c]:
                        continue
                    views = m5[c][mode]
                    for b in C.BOUNDS:
                        cs = [C.score(v, (f >= lvl) & up, h, b)
                              for v, (f, up) in zip(views, CV.baseline_forecasts(views, side, h, holt)[pred])]
                        f1[c][cell, h, b] = {str(v['seed']): S.f1_at(x) for v, x in zip(views, cs)}
                        out['pooled_f1']['%s %s %s h=%d %s' % (pred, c, cell, h, b)] = C.report(cs)['lag_f1']
        for c, checks in CHECKS.items():
            for name, (con, rule) in checks.items():
                terms = S.CONTRASTS[con]
                for h in K.HORIZONS:
                    for b in C.BOUNDS:
                        d = {s: (None if any(f1[c][t, h, b][s] is None for t, _ in terms)
                                 else sum(k * f1[c][t, h, b][s] for t, k in terms)) for s in f1[c][terms[0][0], h, b]}
                        iv = S.intervals(d)
                        row = {k: iv[k] for k in ('n', 'mean', 'boot', 't')}
                        row['holds'] = None if rule is None else S.holds(iv, rule)
                        out['checks']['%s %s h=%d %s' % (pred, name, h, b)] = row
    return out


def main():
    holt = CV.holt_parameters()
    p4, s4 = K.m4_all()
    fz = K.load_json('data/m5-thresholds.json')
    folds = [[s4.index(s) for s in fold] for fold in fz['folds']]
    out = dict(K.provenance('paper/analysis/burstdef.py', [
        'data/m4-split.json', 'data/m4-*.csv', 'data/m5-*.csv', 'data/m5b-*.csv', 'data/m5-thresholds.json',
        'data/m5-thresholds-egress.json', 'data/m5-result.json', 'data/m5b-result.json']),
        predictors=list(PREDS), lgbm='not refitted: about 80 min of fits for 6 settings, over the one-hour limit',
        settings={}, reproduction={})
    for st in SETTINGS:
        K.log('setting %s' % st['name'])
        out['settings'][st['name']] = dict(st, **run_setting(st, folds, holt))
        for k, v in out['settings'][st['name']]['checks'].items():
            if k.endswith(' lo'):
                K.log('  %-26s %+.3f [%+.3f, %+.3f] %s' % (k, v['mean'], v['t'][0], v['t'][1],
                                                         '' if v['holds'] is None else ('holds' if v['holds'] else 'DOES NOT HOLD')))
    # The registered setting must give the frozen levels and the registered
    # EWMA+slope and Holt contrasts (secondary settings of the result files).
    reg = out['settings']['registered']
    thr = {**fz['cells'], **K.load_json('data/m5-thresholds-egress.json')['cells']}
    res = {c: K.load_json(K.M5_RESULT[c])['result']['settings'] for c in 'AB'}
    setting_name = {'ewma_slope': 'EWMA+slope', 'holt': 'Holt'}
    for key, v in reg['thresholds'].items():
        pred, cell, h = key.split()
        out['reproduction']['level ' + key] = v['level'] == thr[cell][h[2:]][pred]['threshold']
    for key, v in reg['checks'].items():
        pred, name, h, b = key.split()
        if b != 'lo':
            continue
        c = 'A' if name in CHECKS['A'] else 'B'
        want = res[c][setting_name[pred]][h[2:]]['contrasts'][CHECKS[c][name][0]]['mean']
        out['reproduction']['contrast ' + key] = abs(v['mean'] - want) < 1e-12
    out['reproduction_exact'] = all(out['reproduction'].values())
    if not out['reproduction_exact']:
        K.log('NOT reproduced: %s' % [k for k, v in out['reproduction'].items() if not v])
    K.write_result('burstdef', out)


if __name__ == '__main__':
    main()
