#!/usr/bin/env python3
# Paper, Phase 1, item 7 (paper/ANALYSIS_PLAN.md): simple baselines on
# Milestone 5's FIFO runs. Exploratory; changes no registered verdict.
#   .venv/bin/python paper/analysis/baselines.py      # paper/results/baselines.json
# In-hand scorer, h = 10 and 25, both bounds. Thresholds by the freeze's rule:
# the 27 Milestone 4 seeds, the frozen 5 folds, best pooled F1 at the lower
# bound (crossval.cross_validate), then Milestone 5 scored once.
#   poll every 1 / 50 / 500 probes (2 ms, 100 ms, 1 s): FQ's reading W at the
#            polled samples only; alarm if W >= level (1..64). A poll whose
#            probe was lost gives no reading. Campaign A.
#   reactive alarm once the reported W reaches Q = 20; nothing chosen. F1 and
#            the delay from the onset to the first report of W >= Q in hand
#            (the first in [onset - 20 ms, end)). Campaign A.
#   fluid    V + (EWMA_0.2(rate) - 250 pkt/s) x h x 2 ms >= level, and the
#            smoothed rate above 250 pkt/s; on the arrival counter read at
#            ingress (FA: V, rate) and at egress (FA-egress: Ve, rate_e), on the
#            same Campaign B FIFO runs. (Milestone 4's seeds carry an
#            interpolated egress counter, as in the FA-egress freeze.)
# Reference: FQ LightGBM (frozen) on the same runs, from the registered result
# files; per-seed differences of F1 against it, both intervals. Also: pooled F1
# with a required lead of 2 and 5 ms, and the fluid model's egress - ingress
# difference on the same runs.
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as K  # noqa: E402
from common import C, CV, E, S, X  # noqa: E402

POLLS = {'poll 2 ms': 1, 'poll 100 ms': 50, 'poll 1 s': 500}
ALPHA = CV.EWMA_ALPHA
MU = C.SERVICE_PPS
FLUID = {'fluid, ingress counter': ('V', 'rate'), 'fluid, egress counter': ('Ve', 'rate_e')}
REACT_EARLY_MS = 20.0


def poll_alarms(run, key, every, level):
    """W >= level at every `every`-th sample (phase 0), nothing elsewhere."""
    x = run['sig'][key]
    out = np.zeros(run['n'], dtype=bool)
    out[::every] = x[::every] >= level
    return out


def fluid_forecast(V, rate, h, period_ms=K.PERIOD_MS, alpha=ALPHA, mu=MU):
    """(V + (EWMA(rate) - mu) x h x period, EWMA(rate) > mu)."""
    lam = pd.Series(np.asarray(rate, dtype=float)).ewm(alpha=alpha, adjust=False).mean().to_numpy()
    return np.asarray(V, dtype=float) + (lam - mu) * h * period_ms / 1000.0, lam > mu


def reactive_delays(view, key, bound, q=C.Q, early_ms=REACT_EARLY_MS):
    """Per burst: in-hand time of the first received report of key >= q in
    [onset - early_ms, end), minus the onset (ms; negative = before it)."""
    hit = view['recv_s'] & (view['sig'][key] >= q)
    t = view['send_s'][hit]
    out = []
    for o, e in zip(view['onsets_ms'][bound], view['ends_ms'][bound]):
        j = np.searchsorted(t, o - early_ms, side='left')
        if j < len(t) and t[j] < e:
            out.append(float(t[j] - o))
    return out


def folds_for(seeds):
    fz = K.load_json('data/m5-thresholds.json')
    assert sorted(fz['seeds']) == sorted(seeds)
    return [[seeds.index(s) for s in fold] for fold in fz['folds']]


def choose(views, fn, h, folds):
    """Index of the level chosen on all M4 seeds, and the out-of-fold F1."""
    _, t_all, oof, _ = CV.cross_validate(views, fn, len(CV.LEVELS), h, folds)
    return t_all, {b: C.lag_f1(oof[b]) for b in C.BOUNDS}


def pooled_f1(cs, lead):
    """Pooled F1 counting only warnings with at least this lead (ms)."""
    a, n = sum(c['alarms'] for c in cs), sum(c['bursts'] for c in cs)
    p = sum(c['alarms_in_time'][lead] for c in cs) / a if a else None
    r = sum(c['bursts_in_time'][lead] for c in cs) / n if n else None
    return None if p is None or r is None else (0.0 if p + r == 0 else 2 * p * r / (p + r))


def scored(views, alarms, h):
    """Pooled metrics and per-seed F1 per bound; also F1 with a required lead
    of 2 and 5 ms (the registered secondary settings)."""
    out = {}
    for b in C.BOUNDS:
        cs = [C.score(v, al, h, b, required=S.LEADS) for v, al in zip(views, alarms)]
        r = C.report(cs)
        out[b] = {'precision': r['lag_precision'], 'recall': r['lag_recall'], 'f1': r['lag_f1'],
                  'alarms': r['alarms'], 'episodes_per_min': r['episodes_per_min'],
                  'f1_lead': {str(L): pooled_f1(cs, L) for L in S.LEADS if L},
                  'f1_per_seed': {str(v['seed']): S.f1_at(c) for v, c in zip(views, cs)}}
    return out


def versus(row, ref):
    """Per-seed F1 difference against the reference, per bound, both intervals."""
    out = {}
    for b in C.BOUNDS:
        iv = S.intervals(E.minus(row[b]['f1_per_seed'], ref[b]))
        out[b] = {k: iv[k] for k in ('n', 'mean', 'boot', 't')}
    return out


def main():
    prefixes4, seeds4 = K.m4_all()
    folds = folds_for(seeds4)
    m4 = [X.on_hand_clock(r) for r in K.load_runs(prefixes4, seeds4, 'fifo')]
    K.log('M4: %d fifo runs' % len(m4))
    pa, sa = K.m5('A')
    pb, sb = K.m5('B')
    m5 = {'A': [X.on_hand_clock(r) for r in K.load_runs(pa, sa, 'fifo', egress_from='interp')],
          'B': [X.on_hand_clock(r) for r in K.load_runs(pb, sb, 'fifo', egress_from='read')]}
    K.log('M5: %d + %d fifo runs' % (len(m5['A']), len(m5['B'])))
    reg = {c: K.load_json(K.M5_RESULT[c])['result'] for c in 'AB'}
    ref = lambda camp, h: {b: reg[camp]['settings'][S.BOUND_SETTING[b]][str(h)]['f1']['FQ'] for b in C.BOUNDS}
    out = dict(K.provenance('paper/analysis/baselines.py', [
        'data/m4-split.json', 'data/m4-fifo-1xx.csv', 'data/m5-fifo-2xx.csv', 'data/m5b-fifo-2xx.csv',
        'data/m5-thresholds.json', 'data/m5-result.json', 'data/m5b-result.json']),
        mu_pps=MU, ewma_alpha=ALPHA, levels=[CV.LEVELS[0], CV.LEVELS[-1]], baselines={}, reference={})
    for h in K.HORIZONS:
        for camp in 'AB':
            row = {}
            for b in C.BOUNDS:
                pooled = reg[camp]['pooled']['FQ']['lgbm'][str(h)][b]
                row[b] = {'f1': pooled['f1'], 'precision': pooled['precision'], 'recall': pooled['recall']}
            out['reference']['FQ LightGBM, %s, h=%d' % (camp, h)] = row
        # Polling, Campaign A.
        for name, every in POLLS.items():
            fn = lambda i, t, every=every: poll_alarms(m4[i], 'W', every, CV.LEVELS[t])
            t, cv_f1 = choose(m4, fn, h, folds)
            row = scored(m5['A'], [poll_alarms(v, 'W', every, CV.LEVELS[t]) for v in m5['A']], h)
            out['baselines']['%s, h=%d' % (name, h)] = {'campaign': 'A', 'level': CV.LEVELS[t], 'cv_f1': cv_f1,
                                                       'm5': row, 'vs_FQ_lgbm': versus(row, ref('A', h))}
            K.log('%s h=%d: level %d, F1 %.3f' % (name, h, CV.LEVELS[t], row['lo']['f1']))
        # Reactive, Campaign A.
        row = scored(m5['A'], [v['sig']['W'] >= C.Q for v in m5['A']], h)
        delays = {b: [x for v in m5['A'] for x in reactive_delays(v, 'W', b)] for b in C.BOUNDS}
        bursts = sum(len(v['onsets_ms']['lo']) for v in m5['A'])
        out['baselines']['reactive at Q, h=%d' % h] = {
            'campaign': 'A', 'level': C.Q, 'm5': row, 'vs_FQ_lgbm': versus(row, ref('A', h)),
            'delay_ms': {b: dict(K.X.quantiles(d), p10=float(np.percentile(d, 10)), found=len(d), bursts=bursts)
                         for b, d in delays.items()}}
        K.log('reactive h=%d: F1 %.3f, delay median %.1f ms' % (h, row['lo']['f1'], np.median(delays['lo'])))
        # Fluid model, Campaign B; then egress - ingress on the same runs.
        for name, (vk, rk) in FLUID.items():
            fc4 = [fluid_forecast(v['sig'][vk], v['sig'][rk], h) for v in m4]
            fn = lambda i, t, fc4=fc4: (fc4[i][0] >= CV.LEVELS[t]) & fc4[i][1]
            t, cv_f1 = choose(m4, fn, h, folds)
            al = [(f >= CV.LEVELS[t]) & up for f, up in (fluid_forecast(v['sig'][vk], v['sig'][rk], h) for v in m5['B'])]
            row = scored(m5['B'], al, h)
            out['baselines']['%s, h=%d' % (name, h)] = {'campaign': 'B', 'level': CV.LEVELS[t], 'cv_f1': cv_f1,
                                                       'm5': row, 'vs_FQ_lgbm': versus(row, ref('B', h))}
            K.log('%s h=%d: level %d, F1 %.3f' % (name, h, CV.LEVELS[t], row['lo']['f1']))
        fl = [out['baselines']['%s, h=%d' % (name, h)]['m5'] for name in FLUID]
        out['baselines']['fluid, egress - ingress counter, h=%d' % h] = {
            'campaign': 'B', 'paired': {b: {k: v for k, v in S.intervals(E.minus(fl[1][b]['f1_per_seed'],
                                                                                 fl[0][b]['f1_per_seed'])).items()
                                            if k in ('n', 'mean', 'boot', 't')} for b in C.BOUNDS}}
    K.write_result('baselines', out)


if __name__ == '__main__':
    main()
