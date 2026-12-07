#!/usr/bin/env python3
# Paper, Phase 1, item 9 (paper/ANALYSIS_PLAN.md): sampling rate. Probes are
# thinned offline from 500 Hz to 250, 100 and 50 Hz. This is the sampling
# rate of the telemetry, not probe overhead: the recorded runs carried 500
# probes per second, and thinning does not change the load the testbed saw.
# Exploratory; changes no registered verdict.
#   .venv/bin/python paper/analysis/sampling.py      # paper/results/sampling.json
# Every f-th probe is kept (f = 1, 2, 5, 10). The signals are rebuilt from the
# kept probes alone (V and the rate from the counter difference between kept
# probes; the egress counter from the kept probes' readings). The ground truth
# stays the full-rate one. Horizons stay at 20 and 50 ms, so h in samples is
# 10/f and 25/f. EWMA+slope (weight 0.2 per sample) and Holt (the parameters
# of the same ms horizon); thresholds re-chosen per rate by the freeze's rule
# on the thinned 27 Milestone 4 seeds; thinned Milestone 5 scored once, on
# the in-hand clock, both bounds. LightGBM is not refitted (over the one-hour
# limit, as for item 6).
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as K  # noqa: E402
from check_csv import read_kv  # noqa: E402
from common import C, CV, S, X  # noqa: E402

FACTORS = (1, 2, 5, 10)
PREDS = ('ewma_slope', 'holt')
CELLS = {'A': ('FQ', 'FA', 'PQ', 'PA'), 'B': ('FQ', 'FA', 'FAe')}
CONTRASTS = {'A': ('PQ-FQ', 'FA-FQ', 'P3'), 'B': ('FAe-FQ', 'FAe-FA')}


def h_samples(h, f):
    return h / f


def thin(g, n_sent, period_ms, f, egress_from=None):
    """The run with every f-th probe kept (probe_seq % f == 0), as
    cells.prepare builds it, but with the full-rate ground truth placed on its
    clock and the probes sent inside bursts marked from it."""
    full = C.prepare(g, n_sent, period_ms, None, egress_from)
    if f == 1:
        return full
    seq = g['probe_seq'].to_numpy(dtype=np.int64)
    gt = g[seq % f == 0].copy()
    gt['probe_seq'] = gt['probe_seq'] // f
    r = C.prepare(gt.reset_index(drop=True), -(-n_sent // f), period_ms * f, None, egress_from)
    shift = (full['t0_ns'] - r['t0_ns']) / 1e6
    on = {b: full['onsets_ms'][b] + shift for b in C.BOUNDS}
    end = {b: full['ends_ms'][b] + shift for b in C.BOUNDS}
    in_burst = {}
    for b in C.BOUNDS:
        i = np.searchsorted(on[b], r['send_s'], side='right') - 1
        inside = (i >= 0) & (r['send_s'] < end[b][np.maximum(i, 0)]) if len(on[b]) else np.zeros(r['n'], bool)
        in_burst[b] = inside & r['recv_s']
    return dict(r, onsets_ms=on, ends_ms=end, in_burst_s=in_burst, bursts=full['bursts'],
                offset_ns=full['offset_ns'], minutes=full['minutes'], thinned_by=f)


def load(prefixes, seeds, mode, f, egress_from=None):
    out = []
    for s in seeds:
        p = K.prefix(prefixes, mode, s)
        sent = read_kv(p + '.sent')
        r = thin(C.s1_rows(p + '.csv'), int(sent['sent']), 1000.0 / float(sent['rate_target']), f, egress_from)
        out.append(X.on_hand_clock(dict(r, seed=s)))
    return out


def cell_of(name):
    return dict(CV.CELLS, FAe=(K.FE.MODE, K.FE.SIDE))[name]


def run_factor(f, folds, holt):
    p4, s4 = K.m4_all()
    m4 = {m: load(p4, s4, m, f) for m in ('fifo', 'prio')}
    m5 = {c: {m: load(K.m5(c)[0], K.m5(c)[1], m, f, S.CAMPAIGNS[c]['egress_from']) for m in ('fifo', 'prio')}
          for c in 'AB'}
    out = {'hz': 500 // f, 'period_ms': K.PERIOD_MS * f, 'levels': {}, 'pooled': {}, 'contrasts': {}}
    for pred in PREDS:
        f1 = {c: {} for c in 'AB'}
        for h in K.HORIZONS:
            hs = h_samples(h, f)
            hp = {hs: holt[h]}
            for cell in ('FQ', 'FA', 'PQ', 'PA', 'FAe'):
                mode, side = cell_of(cell)
                fc4 = CV.baseline_forecasts(m4[mode], side, hs, hp)[pred]
                fn = lambda i, t, fc4=fc4: (fc4[i][0] >= CV.LEVELS[t]) & fc4[i][1]
                _, t_all, oof, _ = CV.cross_validate(m4[mode], fn, len(CV.LEVELS), hs, folds)
                lvl = CV.LEVELS[t_all]
                out['levels']['%s %s h=%d' % (pred, cell, h)] = {'level': lvl, 'cv_f1': C.lag_f1(oof['lo'])}
                for c in 'AB':
                    if cell not in CELLS[c]:
                        continue
                    views = m5[c][mode]
                    for b in C.BOUNDS:
                        cs = [C.score(v, (fc >= lvl) & up, hs, b)
                              for v, (fc, up) in zip(views, CV.baseline_forecasts(views, side, hs, hp)[pred])]
                        f1[c][cell, h, b] = {str(v['seed']): S.f1_at(x) for v, x in zip(views, cs)}
                        r = C.report(cs)
                        out['pooled']['%s %s %s h=%d %s' % (pred, c, cell, h, b)] = {
                            'f1': r['lag_f1'], 'precision': r['lag_precision'], 'recall': r['lag_recall'],
                            'lead_ms_median': r['lead_after_lag_ms'].get('median')}
        for c, cons in CONTRASTS.items():
            for con in cons:
                terms = S.CONTRASTS[con]
                for h in K.HORIZONS:
                    for b in C.BOUNDS:
                        d = {s: (None if any(f1[c][t, h, b][s] is None for t, _ in terms)
                                 else sum(k * f1[c][t, h, b][s] for t, k in terms)) for s in f1[c][terms[0][0], h, b]}
                        iv = S.intervals(d)
                        out['contrasts']['%s %s %s h=%d %s' % (pred, c, con, h, b)] = {
                            k: iv[k] for k in ('n', 'mean', 'boot', 't')}
    return out


def main():
    holt = CV.holt_parameters()
    p4, s4 = K.m4_all()
    fz = K.load_json('data/m5-thresholds.json')
    folds = [[s4.index(s) for s in fold] for fold in fz['folds']]
    out = dict(K.provenance('paper/analysis/sampling.py', [
        'data/m4-split.json', 'data/m4-*.csv', 'data/m5-*.csv', 'data/m5b-*.csv', 'data/m5-thresholds.json',
        'data/m5-thresholds-egress.json', 'data/m5-result.json', 'data/m5b-result.json']),
        label='sampling rate, not probe overhead', predictors=list(PREDS),
        lgbm='not refitted: over the one-hour limit', factors={}, reproduction={})
    for f in FACTORS:
        K.log('thinned by %d (%d Hz)' % (f, 500 // f))
        out['factors'][str(f)] = run_factor(f, folds, holt)
        for pred in PREDS:
            K.log('  %s: FQ F1 %.3f / %.3f, PQ %.3f / %.3f, FA %.3f / %.3f, FA-egress %.3f / %.3f (h = 10 / 25, lo)' % (
                pred, *[out['factors'][str(f)]['pooled']['%s %s %s h=%d lo' % (pred, c, cell, h)]['f1']
                        for c, cell in (('A', 'FQ'), ('A', 'PQ'), ('A', 'FA'), ('B', 'FAe')) for h in K.HORIZONS]))
    # f = 1 must give the frozen levels and the registered EWMA+slope and Holt pooled F1.
    thr = {**fz['cells'], **K.load_json('data/m5-thresholds-egress.json')['cells']}
    for key, v in out['factors']['1']['levels'].items():
        pred, cell, h = key.split()
        out['reproduction']['level ' + key] = v['level'] == thr[cell][h[2:]][pred]['threshold']
    for c in 'AB':
        pooled = K.load_json(K.M5_RESULT[c])['result']['pooled']
        for key, v in out['factors']['1']['pooled'].items():
            pred, camp, cell, h, b = key.split()
            if camp == c:
                out['reproduction']['pooled ' + key] = abs(v['f1'] - pooled[cell][pred][h[2:]][b]['f1']) < 1e-12
    out['reproduction_exact'] = all(out['reproduction'].values())
    if not out['reproduction_exact']:
        K.log('NOT reproduced: %s' % [k for k, v in out['reproduction'].items() if not v])
    K.write_result('sampling', out)


if __name__ == '__main__':
    main()
