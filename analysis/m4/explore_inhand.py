#!/usr/bin/env python3
# Milestone 4, exploratory. NOT pre-registered; it changes no verdict and does
# not touch analysis/m4/frozen.json or data/m4-test.json.
#   .venv/bin/python analysis/m4/explore_inhand.py            # data/m4-explore.json
#   .venv/bin/python analysis/m4/explore_inhand.py --age-only
#   .venv/bin/python analysis/m4/explore_inhand.py --contrasts-only
# Asked after the test evaluation, when the one-burst figure showed that a
# fifo probe's queue reading is fresh when it reaches the collector.
#
# 1. Information age, without a predictor. Per test burst and cell: take the
#    newest probe in hand before the onset and report onset - the time its
#    reading was taken, on the switch's clock:
#      FQ  the probe's egress time (it reads its own queue as it leaves)
#      PQ  last_data_ts (the data queue's depth is written by the last data
#          packet that left)
#      FA, PA  the probe's ingress time (arr_cnt is read there)
#    The clock-offset bound only decides which probe was in hand before the onset.
#
# 2. The scorer on the in-hand clock. An alarm is placed at the time T its
#    report is in hand, not at its probe's send time: it is a true positive if
#    an onset falls in (T, T + h x 2 ms], and it is dropped if T is inside a
#    burst. This is the registered scorer (cells.score) run on on_hand_clock(run),
#    where every probe is "sent" at T with no lag; the in-time share is 1 by
#    construction. Three settings per predictor:
#      frozen     the frozen thresholds (and, for LightGBM, the frozen model:
#                 fitted on the registered target); n/a where nothing was frozen
#      rechosen   thresholds chosen again on the training seeds under this
#                 scorer, by the registered rule (GroupKFold by seed, the
#                 frozen folds, best F1 at the lower bound); LightGBM keeps
#                 the registered target (cached out-of-fold scores)
#      retargeted LightGBM only: also fitted on the in-hand target (an onset
#                 within h after the report is in hand; rows in hand outside
#                 bursts), thresholds chosen the same way
#    All three are scored on the 10 test seeds at both offset bounds, h = 10, 25.
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, '..', 'ml'))
import cells as C  # noqa: E402
import crossval as CV  # noqa: E402
import evaluate_m4 as E  # noqa: E402
from truth import offset_bounds, switch_times, truth  # noqa: E402

OUT = 'data/m4-explore.json'
CACHE = 'build/m4'
HORIZONS = (10, 25)
log = CV.log


# ---- 1. information age -----------------------------------------------------

def info_age(g, mode=None):
    """Per burst of one run and per offset bound: age in ms, at the onset, of the
    newest reading in hand. 'queue': the backlog reading; 'arrival': arr_cnt."""
    tr = truth(g, mode)
    eg, ing, ld = switch_times(g)
    kt = g['ktime_ns'].to_numpy(dtype=np.int64)
    assert np.all(np.diff(kt) >= 0), 'reports do not reach the collector in send order'
    read = {'queue': eg if tr['mode'] == 'fifo' else ld, 'arrival': ing}
    out = {'mode': tr['mode'], 'bursts': len(tr['onsets_us']), 'queue': {}, 'arrival': {}, 'no_probe_in_hand': {}}
    for b, off in zip(C.BOUNDS, offset_bounds(g)):
        j = np.searchsorted(kt, 1000 * tr['onsets_us'].astype(np.int64) + off, side='left') - 1
        ok = j >= 0
        out['no_probe_in_hand'][b] = int((~ok).sum())
        for k, t in read.items():
            out[k][b] = (tr['onsets_us'][ok] - t[j[ok]]) / 1e3
    return out


def quantiles(x):
    x = np.asarray(x, dtype=float)
    if not len(x):
        return {'n': 0, 'median': None, 'p90': None}
    return {'n': int(len(x)), 'median': float(np.median(x)), 'p90': float(np.percentile(x, 90))}


def age_table(sp, seeds):
    ages = {c: {b: [] for b in C.BOUNDS} for c in CV.CELLS}
    for mode in ('fifo', 'prio'):
        for s in seeds:
            a = info_age(C.s1_rows('%s%03d.csv' % (sp['prefixes'][mode], s)))
            for side in C.SIDES:
                for b in C.BOUNDS:
                    ages[E.CELL_OF[mode, side]][b] += list(a[side][b])
    return {c: {b: quantiles(v) for b, v in by.items()} for c, by in ages.items()}


# ---- 2. the scorer on the in-hand clock -------------------------------------

def on_hand_clock(run):
    """The run with every probe placed at the time its report is in hand
    (send time + lag) and no lag left. cells.score, cells.target and the
    cross-validation then work on the in-hand clock unchanged."""
    hand = run['send_s'] + run['lag_s']
    got = hand[run['recv_s']]
    assert np.all(np.diff(got) >= 0), 'reports do not reach the collector in send order'
    in_burst = {}
    for b in C.BOUNDS:
        on, end = run['onsets_ms'][b], run['ends_ms'][b]
        i = np.searchsorted(on, hand, side='right') - 1
        inside = (i >= 0) & (hand < end[np.maximum(i, 0)]) if len(on) else np.zeros(run['n'], bool)
        in_burst[b] = inside & run['recv_s']
    return dict(run, send_s=hand, lag_s=np.where(run['recv_s'], 0.0, np.nan), in_burst_s=in_burst)


def lgbm_scores(fit_runs, eval_runs, side, h, cfg):
    """Fit on the fit runs (their clock decides rows and target), score every
    received probe of the evaluated runs."""
    import models
    rows = [r['recv_s'] & ~r['in_burst_s']['lo'] for r in fit_runs]
    X = np.concatenate([C.features(r['sig'], side)[0][k] for r, k in zip(fit_runs, rows)])
    y = np.concatenate([C.target(r, h, 'lo')[k] for r, k in zip(fit_runs, rows)])
    booster = models.lgbm_fit(X, y, cfg)
    out = []
    for r in eval_runs:
        s = np.full(r['n'], -np.inf)
        s[r['recv_s']] = models.lgbm_predict(booster, C.features(r['sig'], side)[0][r['recv_s']])
        out.append(s)
    return out


def scored(views, alarms, h):
    """Pooled report and per-seed F1 at both bounds, for alarm series per run."""
    out = {}
    for b in C.BOUNDS:
        cs = [C.score(v, al, h, b) for v, al in zip(views, alarms)]
        r = C.report(cs)
        out[b] = {'precision': r['lag_precision'], 'recall': r['lag_recall'], 'f1': r['lag_f1'],
                  'lead_ms_median': r['lead_after_lag_ms'].get('median'), 'alarms_per_min': r['alarms_per_min'],
                  'episodes_per_min': r['episodes_per_min'], 'bursts': r['bursts'],
                  'f1_per_seed': {str(v['seed']): E.seed_metrics(c)['lag_f1'] for v, c in zip(views, cs)}}
    return out


def rescore(sp, frozen):
    train_seeds, test_seeds = sorted(sp['train']), sorted(sp['test'])
    folds = [[train_seeds.index(s) for s in fold] for fold in frozen['cv']['folds']]
    holt, cfg = CV.holt_parameters(), CV.lgbm_settings()
    res = {}
    for mode in ('fifo', 'prio'):
        load = lambda seeds: [C.load_run('%s%03d' % (sp['prefixes'][mode], s)) for s in seeds]
        tr, te = load(train_seeds), load(test_seeds)
        trv, tev = [on_hand_clock(r) for r in tr], [on_hand_clock(r) for r in te]
        log('%s: %d training and %d test runs loaded' % (mode, len(tr), len(te)))
        for cell, (m, side) in {**CV.CELLS, **CV.ABLATION}.items():
            if m != mode:
                continue
            res[cell] = {}
            Xtr = None
            for h in HORIZONS:
                thr_frozen = lambda p: frozen['predictors'][p]['threshold'][cell].get(str(h))
                if cell in CV.CELLS:
                    fc_tr = CV.baseline_forecasts(trv, side, h, holt)
                    fc_te = CV.baseline_forecasts(tev, side, h, holt)
                    for pred in E.BASELINES:
                        al = lambda fc, lvl: [(f >= lvl) & up for f, up in fc]
                        fn = lambda i, t, fc=fc_tr[pred]: (fc[i][0] >= CV.LEVELS[t]) & fc[i][1]
                        _, t_all, oof, _ = CV.cross_validate(trv, fn, len(CV.LEVELS), h, folds)
                        lvl, fz = CV.LEVELS[t_all], thr_frozen(pred)
                        res[cell].setdefault(pred, {})[str(h)] = {
                            'frozen': None if fz is None else dict(scored(tev, al(fc_te[pred], fz), h), threshold=fz),
                            'rechosen': dict(scored(tev, al(fc_te[pred], lvl), h), threshold=lvl,
                                             cv_f1={b: C.lag_f1(oof[b]) for b in C.BOUNDS})}
                # LightGBM, registered target: the frozen model's fit, and its cached out-of-fold scores.
                s_te = lgbm_scores(tr, te, side, h, cfg[h])
                z = np.load('%s/oof_%s_h%d.npz' % (CACHE, cell, h))
                oof_s = [z[str(r['seed'])] for r in tr]
                cand = CV.lgbm_candidates(trv, oof_s)
                _, t_all, oof, _ = CV.cross_validate(trv, CV.lgbm_alarm(oof_s, cand), len(cand), h, folds)
                fz = thr_frozen('lgbm')
                entry = {'frozen': None if fz is None else dict(scored(tev, [s >= fz for s in s_te], h), threshold=fz),
                         'rechosen': dict(scored(tev, [s >= cand[t_all] for s in s_te], h), threshold=cand[t_all],
                                          cv_f1={b: C.lag_f1(oof[b]) for b in C.BOUNDS})}
                # LightGBM fitted on the in-hand target.
                cache = '%s/oofhand_%s_h%d.npz' % (CACHE, cell, h)
                if os.path.exists(cache):
                    z = np.load(cache)
                    oof_s = [z[str(r['seed'])] for r in tr]
                else:
                    if Xtr is None:
                        Xtr = [C.features(r['sig'], side)[0] for r in tr]
                    oof_s = CV.lgbm_oof(trv, side, h, cfg[h], folds, Xtr)
                    np.savez_compressed(cache, **{str(r['seed']): s for r, s in zip(tr, oof_s)})
                cand = CV.lgbm_candidates(trv, oof_s)
                _, t_all, oof, _ = CV.cross_validate(trv, CV.lgbm_alarm(oof_s, cand), len(cand), h, folds)
                s_hand = lgbm_scores(trv, tev, side, h, cfg[h])
                entry['retargeted'] = dict(scored(tev, [s >= cand[t_all] for s in s_hand], h), threshold=cand[t_all],
                                           cv_f1={b: C.lag_f1(oof[b]) for b in C.BOUNDS})
                res[cell].setdefault('lgbm', {})[str(h)] = entry
                log('%s h=%d rescored' % (cell, h))
    return res


def contrasts(res):
    """Per-seed paired differences of F1 on the in-hand clock, with the
    registered bootstrap interval. No verdict rule: exploratory."""
    out = []
    f1 = lambda cell, pred, h, var, b: (res[cell][pred][str(h)].get(var) or {}).get(b, {}).get('f1_per_seed')
    for h in HORIZONS:
        for pred in CV.PREDICTORS:
            for var in ('frozen', 'rechosen', 'retargeted'):
                for b in C.BOUNDS:
                    c = {k: f1(k, pred, h, var, b) for k in CV.CELLS}
                    if any(v is None for v in c.values()):
                        continue
                    for what, d in (('PQ - FQ', E.minus(c['PQ'], c['FQ'])), ('PA - FA', E.minus(c['PA'], c['FA'])),
                                    ('FA - FQ', E.minus(c['FA'], c['FQ'])), ('PA - PQ', E.minus(c['PA'], c['PQ'])),
                                    ('(PA - PQ) - (FA - FQ)', E.minus(E.minus(c['PA'], c['PQ']), E.minus(c['FA'], c['FQ'])))):
                        ci = E.paired_ci(d, '>')
                        out.append({'h': h, 'predictor': pred, 'setting': var, 'bound': b, 'what': what,
                                    'mean': ci['mean'], 'ci': ci['ci'], 'n': ci['n']})
    return out


def print_ages(ages):
    print('Age of the newest reading in hand at the onset, ms (median / p90), test bursts')
    print('%-4s %-34s %18s %18s %6s' % ('cell', 'reading taken at', 'lower bound', 'upper bound', 'bursts'))
    what = {'FQ': "the probe's egress", 'PQ': 'last_data_ts', 'FA': "the probe's ingress", 'PA': "the probe's ingress"}
    for c in ('FQ', 'PQ', 'FA', 'PA'):
        a = ages[c]
        print('%-4s %-34s %8.1f / %7.1f %8.1f / %7.1f %6d' % (
            c, what[c], a['lo']['median'], a['lo']['p90'], a['hi']['median'], a['hi']['p90'], a['lo']['n']))


def print_rescore(res, test):
    f = lambda v, p='%.3f': '   -  ' if v is None else p % v
    for h in HORIZONS:
        print('\nh = %d (%d ms), in-hand clock, test seeds; registered scorer in the last column' % (h, 2 * h))
        print('%-7s %-10s %-10s %8s %6s %6s %6s %6s %6s %6s | %s' % (
            'cell', 'predictor', 'setting', 'thr', 'P', 'R', 'F1', 'F1 up', 'lead', 'ep/min', 'registered lag-F1'))
        for cell in list(CV.CELLS) + list(CV.ABLATION):
            for pred, by in res[cell].items():
                reg = test['pooled'].get(cell, {}).get(pred, {}).get(str(h), {}).get('own')
                for var, r in by[str(h)].items():
                    if r is None:
                        print('%-7s %-10s %-10s %s' % (cell, CV.LABEL[pred], var, 'n/a (nothing was frozen)'))
                        continue
                    lo, hi = r['lo'], r['hi']
                    print('%-7s %-10s %-10s %8s %6s %6s %6s %6s %6s %6.1f | %s' % (
                        cell, CV.LABEL[pred], var, '%.4f' % r['threshold'] if pred == 'lgbm' else '%d' % r['threshold'],
                        f(lo['precision']), f(lo['recall']), f(lo['f1']), f(hi['f1']), f(lo['lead_ms_median'], '%.1f'),
                        lo['episodes_per_min'], 'n/a' if reg is None else '%.3f' % reg['lo']['lag_f1']))


def print_contrasts(rows):
    print('\nPer-seed paired differences of F1 on the in-hand clock: mean [95% interval], 10 test seeds')
    print('%3s %-10s %-10s %-22s %26s %26s' % ('h', 'predictor', 'setting', 'difference', 'lower bound', 'upper bound'))
    by = {}
    for r in rows:
        by.setdefault((r['h'], r['predictor'], r['setting'], r['what']), {})[r['bound']] = r
    for (h, pred, var, what), v in by.items():
        c = lambda r: '%+.3f [%+.3f, %+.3f]' % (r['mean'], r['ci'][0], r['ci'][1])
        print('%3d %-10s %-10s %-22s %26s %26s' % (h, CV.LABEL[pred], var, what, c(v['lo']), c(v['hi'])))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--age-only', action='store_true')
    ap.add_argument('--contrasts-only', action='store_true', help='recompute the paired differences from ' + OUT)
    a = ap.parse_args()
    if a.contrasts_only:
        with open(OUT) as f:
            out = json.load(f)
        out['in_hand_contrasts'] = contrasts(out['in_hand_clock'])
        with open(OUT, 'w') as f:
            json.dump(out, f, indent=1)
        print_contrasts(out['in_hand_contrasts'])
        return
    with open(CV.SPLIT) as f:
        sp = json.load(f)
    with open(CV.FROZEN) as f:
        frozen = json.load(f)
    out = {'exploratory': True, 'pre_registered': False, 'seeds': sorted(sp['test']),
           'information_age_ms': age_table(sp, sorted(sp['test']))}
    print_ages(out['information_age_ms'])
    if not a.age_only:
        with open(E.OUT) as f:
            test = json.load(f)
        out['in_hand_clock'] = rescore(sp, frozen)
        out['in_hand_contrasts'] = contrasts(out['in_hand_clock'])
        with open(OUT, 'w') as f:
            json.dump(out, f, indent=1)
        log('wrote %s' % OUT)
        print_rescore(out['in_hand_clock'], test)
        print_contrasts(out['in_hand_contrasts'])


if __name__ == '__main__':
    main()
