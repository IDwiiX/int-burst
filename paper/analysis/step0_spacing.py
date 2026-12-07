#!/usr/bin/env python3
# Paper, Phase 2, Step 0: does the time since the last report (R) explain the
# lane's gain at low sampling rates (Phase 1, item 9)? Exploratory; changes no
# registered verdict.
#   .venv/bin/python paper/analysis/step0_spacing.py      # paper/results/step0.json
# The explanation tested: during a build-up a FIFO probe leaves later than the
# one before it by the growth of its wait, so reports reach the collector
# further apart than probes were sent (receive gap / send gap = 1 + dW/ds),
# and R at the onset grows; at sparse sampling this may no longer be small
# against the horizon.
# Milestone 5 Campaign A, thinned as in item 9 (every f-th probe; f = 1, 2, 5,
# 10 for 500, 250, 100, 50 Hz), ground truth at full rate.
#   R        per onset: time since the newest kept report arrived (age_model's R),
#            per cell (one probe stream per transport: FQ = FA, PQ = PA); also
#            each cell's reading age at the onset
#   spacing  for consecutive kept reports in hand in the 50 ms before an onset:
#            receive gap / send gap, and 1 + dW/ds (W = stay at s1)
#   dR       per seed: median R of the FIFO run - median R of the prio run
#   gap      per seed: PQ - FQ F1 at that rate (EWMA+slope and Holt at the
#            levels item 9 chose, sampling.json), in-hand scorer
#   checks   (a) across rates: dR against the gap;
#            (b) within a rate, across the 20 seeds: Spearman's rho of dR and gap;
#            (c) dose: every prio report delayed by the mean dR of that rate,
#                PQ rescored; the share of the gap that goes away.
import os
import sys

import numpy as np
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import age_model as A  # noqa: E402
import common as K  # noqa: E402
import sampling as SM  # noqa: E402
from common import C, CV, E, S, X  # noqa: E402
from truth import offset_bounds, truth  # noqa: E402

FACTORS = SM.FACTORS
WINDOW_MS = 50.0
PREDS = SM.PREDS


def at_onsets(g, f, mode=None):
    """age_model.per_burst with only every f-th probe (probe_seq % f == 0)
    reporting. Truth and offsets from all probes."""
    tr = truth(g, mode)
    eg, ing, ld, kt, _ = A._cols(g)
    idx = np.flatnonzero(g['probe_seq'].to_numpy(dtype=np.int64) % f == 0)
    on = tr['onsets_us'].astype(np.int64)
    out = {'mode': tr['mode'], 'bursts': int(len(on))}
    q_read = eg if tr['mode'] == 'fifo' else ld
    for b, off in zip(C.BOUNDS, offset_bounds(g)):
        jk = np.searchsorted(kt[idx], 1000 * on + off, side='left') - 1
        ok = jk >= 0
        j, o = idx[jk[ok]], on[ok]
        out[b] = {'R': (1000 * o + off - kt[j]) / 1e6, 'd': (kt[j] - off - 1000 * eg[j]) / 1e6,
                  'age_egress': (o - eg[j]) / 1e3, 'age_ingress': (o - ing[j]) / 1e3, 'age_queue': (o - q_read[j]) / 1e3}
    return out


def spacing(g, window_ms=WINDOW_MS, f=1, mode=None):
    """For consecutive kept reports both in hand in the window_ms before an
    onset: receive gap / send gap, and 1 + (change of stay at s1) / send gap."""
    tr = truth(g, mode)
    eg, ing, _, kt, send = A._cols(g)
    idx = np.flatnonzero(g['probe_seq'].to_numpy(dtype=np.int64) % f == 0)
    k, s, w = kt[idx], send[idx], (eg - ing)[idx] * 1000.0
    on = tr['onsets_us'].astype(np.int64)
    out = {}
    for b, off in zip(C.BOUNDS, offset_bounds(g)):
        ratio, onew = [], []
        for o in 1000 * on + off:
            m = np.flatnonzero((k >= o - window_ms * 1e6) & (k < o))
            if len(m) < 2:
                continue
            ds = np.diff(s[m]).astype(float)
            ratio += list(np.diff(k[m]) / ds)
            onew += list(1 + np.diff(w[m]) / ds)
        out[b] = {'pairs': len(ratio), 'ratio_median': float(np.median(ratio)) if ratio else None,
                  'one_plus_dw_median': float(np.median(onew)) if onew else None,
                  'ratio_mean': float(np.mean(ratio)) if ratio else None}
    return out


def delayed(view, delta_ms):
    """An in-hand view with every report in hand delta_ms later (bursts
    re-placed on the new times)."""
    return X.on_hand_clock(dict(view, lag_s=np.where(view['recv_s'], delta_ms, np.nan)))


def per_seed_f1(views, side, h, f, pred, level, holt):
    hs = SM.h_samples(h, f)
    fc = CV.baseline_forecasts(views, side, hs, {hs: holt[h]})[pred]
    return {str(v['seed']): S.f1_at(C.score(v, (x >= level) & up, hs, 'lo')) for v, (x, up) in zip(views, fc)}


def summary(d):
    iv = S.intervals(d)
    return {k: iv[k] for k in ('n', 'mean', 'boot', 't')}


def main():
    prefixes, seeds = K.m5('A')
    holt = CV.holt_parameters()
    samp = K.load_json('paper/results/sampling.json')
    rows = {m: A.rows(prefixes, seeds, m) for m in ('fifo', 'prio')}
    out = dict(K.provenance('paper/analysis/step0_spacing.py', [
        'data/m5-{fifo,prio}-2xx.csv', 'paper/results/sampling.json']),
        window_ms=WINDOW_MS, seeds=seeds, factors={}, reproduction={})
    for f in FACTORS:
        K.log('f = %d' % f)
        res = {'hz': 500 // f, 'R': {}, 'age': {}, 'spacing': {}, 'dR_per_seed': {}, 'gap': {}, 'rho': {}, 'dose': {}}
        on = {m: [at_onsets(g, f, m) for g in rows[m]] for m in rows}
        for b in C.BOUNDS:
            for m, cells in (('fifo', ('FQ', 'FA')), ('prio', ('PQ', 'PA'))):
                R = np.concatenate([x[b]['R'] for x in on[m]])
                res['R']['%s %s' % (m, b)] = dict(A.q(R), cells=list(cells))
                for cell, key in zip(cells, ('age_egress' if m == 'fifo' else 'age_queue', 'age_ingress')):
                    res['age']['%s %s' % (cell, b)] = A.q(np.concatenate([x[b][key] for x in on[m]]))
            res['dR_per_seed'][b] = {str(s): float(np.median(fi[b]['R']) - np.median(pr[b]['R']))
                                     for s, fi, pr in zip(seeds, on['fifo'], on['prio'])}
            res['dR_' + b] = summary(res['dR_per_seed'][b])
        for m in rows:
            sp = [spacing(g, WINDOW_MS, f, m) for g in rows[m]]
            res['spacing'][m] = {b: {'pairs': sum(x[b]['pairs'] for x in sp),
                                     'ratio_median_of_runs': float(np.median([x[b]['ratio_median'] for x in sp if x[b]['ratio_median'] is not None])),
                                     'one_plus_dw_median_of_runs': float(np.median([x[b]['one_plus_dw_median'] for x in sp if x[b]['one_plus_dw_median'] is not None]))}
                                 for b in C.BOUNDS}
        views = {m: SM.load(prefixes, seeds, m, f, S.CAMPAIGNS['A']['egress_from']) for m in ('fifo', 'prio')}
        dose_ms = res['dR_lo']['mean']
        late = [delayed(v, dose_ms) for v in views['prio']]
        dr = res['dR_per_seed']['lo']
        for pred in PREDS:
            for h in K.HORIZONS:
                lv = lambda cell: samp['factors'][str(f)]['levels']['%s %s h=%d' % (pred, cell, h)]['level']
                fq = per_seed_f1(views['fifo'], 'queue', h, f, pred, lv('FQ'), holt)
                pq = per_seed_f1(views['prio'], 'queue', h, f, pred, lv('PQ'), holt)
                pq_late = per_seed_f1(late, 'queue', h, f, pred, lv('PQ'), holt)
                gap, gap_late = E.minus(pq, fq), E.minus(pq_late, fq)
                key = '%s h=%d' % (pred, h)
                res['gap'][key] = dict(summary(gap), per_seed=gap)
                ok = [s for s in gap if gap[s] is not None]
                rho = stats.spearmanr([dr[s] for s in ok], [gap[s] for s in ok])
                res['rho'][key] = {'rho': float(rho.statistic), 'p': float(rho.pvalue), 'n': len(ok)}
                g0, g1 = summary(gap), summary(gap_late)
                res['dose'][key] = {'delay_ms': dose_ms, 'gap': g0, 'gap_with_prio_delayed': g1,
                                    'share_removed': None if g0['mean'] == 0 else 1 - g1['mean'] / g0['mean']}
                want = samp['factors'][str(f)]['contrasts']['%s A PQ-FQ h=%d lo' % (pred, h)]['mean']
                out['reproduction']['f=%d %s' % (f, key)] = abs(g0['mean'] - want) < 1e-12
                K.log('  %s: gap %+.3f, dR %+.2f ms, rho %+.2f, gap with prio delayed %+.3f (%.0f%% removed)' % (
                    key, g0['mean'], dose_ms, rho.statistic, g1['mean'], 100 * res['dose'][key]['share_removed']))
        out['factors'][str(f)] = res
    out['reproduction_exact'] = all(out['reproduction'].values())
    K.write_result('step0', out)


if __name__ == '__main__':
    main()
