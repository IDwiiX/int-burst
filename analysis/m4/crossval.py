#!/usr/bin/env python3
# Milestone 4, Phase 5: cross-validation on the training seeds of
# data/m4-split.json, then the freeze. The test seeds are never read here.
#   .venv/bin/python analysis/m4/crossval.py            # data/m4-cv.json and the table
#   .venv/bin/python analysis/m4/crossval.py --freeze   # also analysis/m4/frozen.json
#   .venv/bin/python analysis/m4/crossval.py --table    # print the table of data/m4-cv.json again
# LightGBM out-of-fold scores are kept in build/m4/ and reused; --refit ignores them.
#
# Cells: FQ, FA (fifo run of a seed) and PQ, PA (its prio run); Q = queue-side
# signal, A = arrival-side signal (cells.py). Predictors in every cell:
#   ewma_slope  EWMA (alpha 0.2) of the cell's scalar + h x its slope >= level, slope > 0
#   holt        Holt's level + h x trend >= level, trend > 0; (alpha, beta) per
#               h from Phase 1 (data/m4-holt-cv.json)
#   lgbm        Milestone 3's frozen settings per h (analysis/ml/frozen.json),
#               retrained on the cell's features; alarm = score >= threshold
# plus the ablation: arrival-side LightGBM on the arrival rate alone (cells
# FA-rate, PA-rate), at h = 10 as registered and at h = 25.
#
# The fifo cells at h = 5 and 10 are not applicable (SPEC.md, amendment of
# 2026-11-16): a fifo probe sent that close to an onset is still in the queue
# when it comes, so no warning can be in time whatever the predictor. Nothing
# is fitted or chosen there; only the ceiling is reported (cells.warnable).
#
# GroupKFold by seed, 5 folds, the same folds in every cell. The only thing
# chosen is the alarm threshold per cell, predictor and h, to maximise the
# pooled lag-adjusted F1 at the lower clock-offset bound. In the
# cross-validated table each fold is scored with the threshold chosen on the
# other four (LightGBM: on their out-of-fold scores); the frozen threshold is
# the one chosen on all training seeds. Ties go to the lower threshold.
import argparse
import json
import os
import sys
import time

import numpy as np
from sklearn.model_selection import GroupKFold

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, '..', 'ml'))
import cells as C  # noqa: E402

SPLIT = 'data/m4-split.json'
OUT = 'data/m4-cv.json'
FROZEN = os.path.join(HERE, 'frozen.json')
M3_FROZEN = os.path.join(HERE, '..', 'ml', 'frozen.json')
HOLT_CV = 'data/m4-holt-cv.json'
CACHE = 'build/m4'

CELLS = {'FQ': ('fifo', 'queue'), 'FA': ('fifo', 'arrival'), 'PQ': ('prio', 'queue'), 'PA': ('prio', 'arrival')}
ABLATION = {'FA-rate': ('fifo', 'rate'), 'PA-rate': ('prio', 'rate')}
ABLATION_HORIZONS = (10, 25)
PRIMARY_H = 10                                      # registered; within prio, and the ceiling
ACROSS_H = 25                                       # predictors compared across transports
NA = 'n/a (no in-time warning possible)'
SCALAR = {'queue': 'W', 'arrival': 'V', 'egress': 'Ve'}
PREDICTORS = ('ewma_slope', 'holt', 'lgbm')
LABEL = {'ewma_slope': 'EWMA+slope', 'holt': 'Holt', 'lgbm': 'LightGBM'}
EWMA_ALPHA = 0.2
LEVELS = [float(x) for x in range(1, 65)]          # the level a baseline's forecast must reach
N_FOLDS = 5
LGBM_CANDIDATES = 120                               # score levels at which 0.01% .. 30% of the rows alarm


def log(msg):
    print('[%s] %s' % (time.strftime('%H:%M:%S'), msg), file=sys.stderr, flush=True)


def not_applicable(mode, h):
    """The fifo cells at h = 5 and 10: no probe sent in the window can be in hand in time."""
    return mode == 'fifo' and h < ACROSS_H


def make_folds(seeds, k=N_FOLDS):
    """Validation seeds of each fold: GroupKFold over the sorted seeds."""
    seeds = np.array(sorted(seeds))
    return [sorted(int(s) for s in seeds[va])
            for _, va in GroupKFold(k).split(np.zeros(len(seeds)), groups=seeds)]


def choose(counts, idx):
    """Index of the threshold with the best lag-adjusted F1 pooled over the runs
    idx. counts[t][i]: score() counts of threshold t (ascending) on run i. Ties
    go to the lower threshold."""
    f1 = [C.lag_f1([row[i] for i in idx]) for row in counts]
    return int(np.argmax(f1))


def cross_validate(runs, alarm_fn, n_thr, h, folds):
    """Thresholds for one predictor in one cell at one h.
    alarm_fn(i, t): alarm series of run i at threshold index t.
    folds: run indices held out in each fold.
    Returns the pick of each fold, the pick on all runs, and score() counts per
    run and bound: out of fold (each run at its fold's pick) and at the pick on
    all runs."""
    n = len(runs)
    lo = [[C.score(runs[i], alarm_fn(i, t), h, 'lo') for i in range(n)] for t in range(n_thr)]
    hi = lambda i, t: C.score(runs[i], alarm_fn(i, t), h, 'hi')
    picks, oof = [], {b: [None] * n for b in C.BOUNDS}
    for val in folds:
        t = choose(lo, [i for i in range(n) if i not in val])
        picks.append(t)
        for i in val:
            oof['lo'][i], oof['hi'][i] = lo[t][i], hi(i, t)
    t_all = choose(lo, range(n))
    at_all = {'lo': lo[t_all], 'hi': [hi(i, t_all) for i in range(n)]}
    return picks, t_all, oof, at_all


def summarise(runs, thresholds, picks, t_all, oof, at_all):
    # Per seed, lag_f1() is -1 when the seed has no burst or no alarm: written as null.
    f1 = lambda c: (lambda v: None if v < 0 else v)(C.lag_f1([c]))
    seed_f1 = lambda cs: {str(r['seed']): f1(c) for r, c in zip(runs, cs)}
    return {'threshold': thresholds[t_all], 'fold_thresholds': [thresholds[t] for t in picks],
            'cv': {b: C.report(oof[b]) for b in C.BOUNDS},
            'cv_lag_f1_per_seed': {b: seed_f1(oof[b]) for b in C.BOUNDS},
            'all_training_seeds_at_frozen_threshold': {b: C.report(at_all[b]) for b in C.BOUNDS}}


def baseline_forecasts(runs, side, h, holt_params):
    x = SCALAR[side]
    return {'ewma_slope': [C.ewma_forecast(r['sig'][x], h, EWMA_ALPHA) for r in runs],
            'holt': [C.holt_forecast(r['sig'][x], h, holt_params[h]['alpha'], holt_params[h]['beta'])
                     for r in runs]}


def lgbm_oof(runs, side, h, cfg, folds, X):
    """Out-of-fold LightGBM scores per run (NaN where the probe did not arrive).
    A fold's model is fitted on the other folds' received probes sent outside
    bursts (lower bound) and scores every received probe of its own runs."""
    import models
    rows = [r['recv_s'] & ~r['in_burst_s']['lo'] for r in runs]
    y = [C.target(r, h, 'lo') for r in runs]
    scores = [np.full(r['n'], np.nan, dtype=np.float32) for r in runs]
    for fi, val in enumerate(folds):
        tr = [i for i in range(len(runs)) if i not in val]
        Xtr = np.concatenate([X[i][rows[i]] for i in tr])
        ytr = np.concatenate([y[i][rows[i]] for i in tr])
        t = time.time()
        booster = models.lgbm_fit(Xtr, ytr, cfg)
        for i in val:
            scores[i][runs[i]['recv_s']] = models.lgbm_predict(booster, X[i][runs[i]['recv_s']])
        log('  lgbm %s h=%d fold %d: %d rows, %d positive, %.0f s' % (
            side, h, fi, len(ytr), int(ytr.sum()), time.time() - t))
    return scores


def lgbm_candidates(runs, scores):
    """Score levels at which 0.01% to 30% of the rows outside bursts alarm."""
    s = np.concatenate([sc[r['recv_s'] & ~r['in_burst_s']['lo']] for r, sc in zip(runs, scores)])
    return [float(x) for x in np.unique(np.quantile(s, 1 - np.geomspace(1e-4, 0.3, LGBM_CANDIDATES)))]


def lgbm_alarm(scores, thresholds):
    return lambda i, t: np.nan_to_num(scores[i], nan=-np.inf) >= thresholds[t]


def run_cell(name, runs, side, horizons, folds, holt_params, lgbm_cfg, refit, baselines=True):
    out = {p: {} for p in (PREDICTORS if baselines else ('lgbm',))}
    X = [C.features(r['sig'], side)[0] for r in runs]
    for h in horizons:
        if not_applicable(runs[0]['mode'], h):
            for pred in out:
                out[pred][str(h)] = {'na': NA}
            continue
        if baselines:
            for pred, fc in baseline_forecasts(runs, side, h, holt_params).items():
                alarm = lambda i, t, fc=fc: (fc[i][0] >= LEVELS[t]) & fc[i][1]
                out[pred][str(h)] = summarise(runs, LEVELS, *cross_validate(runs, alarm, len(LEVELS), h, folds))
        cache = '%s/oof_%s_h%d.npz' % (CACHE, name, h)
        if os.path.exists(cache) and not refit:
            z = np.load(cache)
            scores = [z[str(r['seed'])] for r in runs]
            log('  %s h=%d: out-of-fold scores from %s' % (name, h, cache))
        else:
            scores = lgbm_oof(runs, side, h, lgbm_cfg[h], folds, X)
            np.savez_compressed(cache, **{str(r['seed']): s for r, s in zip(runs, scores)})
        thr = lgbm_candidates(runs, scores)
        res = summarise(runs, thr, *cross_validate(runs, lgbm_alarm(scores, thr), len(thr), h, folds))
        out['lgbm'][str(h)] = dict(res, candidates=len(thr))
        log('%s h=%d done' % (name, h))
    return out


def holt_parameters():
    with open(HOLT_CV) as f:
        d = json.load(f)['holt']
    return {int(h): d[h]['lag_f1']['chosen'] for h in d}


def lgbm_settings():
    with open(M3_FROZEN) as f:
        m = json.load(f)['models']['lgbm']
    return {int(h): {k: v[k] for k in ('num_leaves', 'learning_rate', 'rounds')} for h, v in m.items()}


def table_rows(res, h, bound):
    """One line per cell and predictor at horizon h: the columns of the 2 x 2 table."""
    f = lambda v, p='%.3f': '-' if v is None else p % v
    w = res['warnable']
    rows = []
    for cell, (mode, _) in {**CELLS, **ABLATION}.items():
        for pred in PREDICTORS:
            x = res['cells'][cell].get(pred, {}).get(str(h))
            if x is None:
                continue
            if 'na' in x:
                rows.append('%-7s %-10s %s; ceiling %d of %d bursts' % (
                    cell, LABEL[pred], x['na'], w[mode][bound][str(h)][0], w[mode][bound][str(h)][1]))
                continue
            r = x['cv'][bound]
            thr = '%.4f' % x['threshold'] if pred == 'lgbm' else '%d' % x['threshold']
            rows.append('%-7s %-10s %6s %6s %6s %6s %7s %7s %7.1f %6.1f' % (
                cell, LABEL[pred], thr, f(r['lag_precision']), f(r['lag_recall']), f(r['lag_f1']),
                f(r['in_time_share']), f(r['lead_after_lag_ms'].get('median'), '%.1f'),
                r['alarms_per_min'], r['episodes_per_min']))
    return rows


def print_table(res, horizons=None):
    print('Cross-validated on the %d training seeds, %d folds by seed; each fold is scored with the' % (
        len(res['train_seeds']), len(res['folds'])))
    print('threshold picked on the other four. Columns:')
    print('  thr      frozen threshold (level for the baselines, score for LightGBM)')
    print('  lag-P/R/F1  an alarm counts only if its report is in hand before the onset')
    print('  in-time  bursts warned in time / bursts with an alarm in the window')
    print('  lead     median lead after lag, ms')
    print('  al/min   alarm samples per minute;  ep/min: samples < 100 ms apart merged')
    head = '%-7s %-10s %6s %6s %6s %6s %7s %7s %7s %6s' % (
        'cell', 'predictor', 'thr', 'lag-P', 'lag-R', 'lag-F1', 'in-time', 'lead', 'al/min', 'ep/min')
    for h in horizons or res['horizons']:
        for b, what in (('lo', 'lower clock-offset bound (thresholds chosen here)'),
                        ('hi', 'upper clock-offset bound')):
            print('\nh = %d samples (%d ms), %s' % (h, 2 * h, what))
            print(head)
            print('\n'.join(table_rows(res, h, b)))
    print('\nCeiling: bursts for which some probe was sent in the window, outside a burst, and was in')
    print('hand before the onset (lower bound; upper bound in brackets)')
    for mode, w in res['warnable'].items():
        print('  %s  %s' % (mode, '   '.join('h=%s: %d of %d (%d)' % (h, w['lo'][h][0], w['lo'][h][1], w['hi'][h][0])
                                           for h in w['lo'])))


def better_baselines(res):
    """Per cell and horizon that keeps its predictors: the baseline with the
    higher cross-validated lag-adjusted F1 at the lower offset bound (H3's
    "better baseline"; a tie goes to EWMA+slope)."""
    base = ('ewma_slope', 'holt')
    out = {}
    for cell in CELLS:
        out[cell] = {}
        for h, x in res['cells'][cell]['lgbm'].items():
            if 'na' not in x:
                f1 = {p: res['cells'][cell][p][h]['cv']['lo']['lag_f1'] for p in base}
                out[cell][h] = max(base, key=lambda p: -1.0 if f1[p] is None else f1[p])
    return out


def freeze(res, holt_params, lgbm_cfg):
    import lightgbm
    import pandas
    import sklearn
    import models
    cells = {**CELLS, **ABLATION}
    # None where the cell is not applicable at that h: nothing was chosen.
    thr = lambda pred: {c: {h: v.get('threshold') for h, v in res['cells'][c][pred].items()}
                        for c in cells if pred in res['cells'][c]}
    frozen = {
        'note': 'Milestone 4. Chosen on the %d training seeds only (analysis/m4/crossval.py), before any test '
                'seed was read. Do not edit after the test evaluation.' % len(res['train_seeds']),
        'split': SPLIT, 'train_seeds': res['train_seeds'],
        'labels': {'Q': C.Q, 'min_ms': 10, 'merge_ms': 100, 'grid_ms': 2,
                   'backlog': {'fifo': "probes' own deq_qdepth at their egress_ts",
                               'prio': 'last_data_qdepth at last_data_ts'}},
        'horizons': list(C.HORIZONS), 'period_ms': 2.0,
        'horizon_roles': {'across_transports': ACROSS_H,
                          'within_transport': {'prio': [PRIMARY_H, ACROSS_H], 'fifo': [ACROSS_H]},
                          'ceiling': list(C.HORIZONS), 'pq_in_time_share_50pct': [PRIMARY_H, ACROSS_H]},
        'not_applicable': {'cells': [c for c, (m, _) in cells.items() if m == 'fifo'],
                           'horizons': [h for h in C.HORIZONS if not_applicable('fifo', h)],
                           'reported_as': NA,
                           'why': 'training seeds: a probe sent in the window was in hand before the onset '
                                  'for %s of %d bursts' % (
                                      ' and '.join('%d (h = %s)' % (res['warnable']['fifo']['lo'][str(h)][0], h)
                                                   for h in C.HORIZONS if not_applicable('fifo', h)),
                                      res['warnable']['fifo']['lo'][str(PRIMARY_H)][1]),
                           'instead': 'the ceiling (cells.warnable); thresholds are null'},
        'cells': {c: {'transport': m, 'signal': s} for c, (m, s) in cells.items()},
        'signals': {'queue': {'scalar': 'W as reported (fifo: own qdepth; prio: last_data_qdepth)',
                              'second': 'matching delay in ms (fifo: own qtime; prio: last_data_qtime)'},
                    'arrival': {'scalar': 'virtual backlog V', 'second': 'arrival rate in pkt/s'},
                    'virtual_backlog': {'service_pps': C.SERVICE_PPS, 'cap': C.DEPTH, 'start': 0,
                                        'min_dt_s': C.MIN_DT_S},
                    'missing_probe': 'holds the previous sample, raises no alarm, is no training row'},
        'scoring': {'scorer': 'telemetry_lag.lag_score in ms',
                    'sent': "the alarm probe's send_ns", 'lag': 'collector receive time - send_ns',
                    'deadline': 'onset on the collector clock, with either offset bound',
                    'bounds': {'lo': 'max(send_ns - ingress_ts): deadlines earliest',
                               'hi': 'min(receive time - egress_ts)'},
                    'h_ms': 'h x 2', 'alarms_inside_bursts': 'dropped (burst placed with the same bound)',
                    'episode_gap_ms': C.EPISODE_GAP_MS},
        'cv': {'scheme': 'GroupKFold by seed', 'folds': res['folds'],
               'criterion': 'pooled lag-adjusted F1 at the lower offset bound',
               'ties': 'lower threshold'},
        'predictors': {
            'ewma_slope': {'alpha': EWMA_ALPHA, 'alarm': 'ewma + h x slope >= threshold and slope > 0',
                           'candidates': [LEVELS[0], LEVELS[-1]], 'threshold': thr('ewma_slope')},
            'holt': {'alpha_beta': {str(h): holt_params[h] for h in C.HORIZONS},
                     'alarm': 'level + h x trend >= threshold and trend > 0',
                     'candidates': [LEVELS[0], LEVELS[-1]], 'threshold': thr('holt')},
            'lgbm': {'fixed': dict(models.LGBM_FIXED,
                                   scale_pos_weight='negatives / positives of the training rows'),
                     'per_h': {str(h): lgbm_cfg[h] for h in C.HORIZONS},
                     'features': {s: C.feature_names(s) for s in ('queue', 'arrival', 'rate')},
                     'target': 'an onset within (send time, send time + h x 2 ms], onsets at the lower bound',
                     'training_rows': 'received probes sent outside bursts (lower bound), all training seeds',
                     'alarm': 'score >= threshold', 'threshold': thr('lgbm'),
                     'threshold_from': 'out-of-fold scores of the %d training seeds' % len(res['train_seeds'])}},
        'better_baseline': dict(better_baselines(res),
                                rule='higher cross-validated lag-adjusted F1 at the lower offset bound, '
                                     'training seeds; used by H3'),
        'ablation': {'cells': list(ABLATION), 'horizons': list(ABLATION_HORIZONS), 'features': 'rate',
                     'what': 'arrival-side LightGBM on the arrival rate alone'},
        'versions': {'lightgbm': lightgbm.__version__, 'scikit-learn': sklearn.__version__,
                     'numpy': np.__version__, 'pandas': pandas.__version__},
    }
    with open(FROZEN, 'w') as f:
        json.dump(frozen, f, indent=1)
    log('wrote %s' % os.path.relpath(FROZEN))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--freeze', action='store_true', help='also write analysis/m4/frozen.json')
    ap.add_argument('--refit', action='store_true', help='ignore the cached out-of-fold scores')
    ap.add_argument('--table', action='store_true', help='only print the table of %s' % OUT)
    ap.add_argument('--h', type=int, action='append', help='with --table: only this horizon (repeatable)')
    a = ap.parse_args()
    if a.table:
        with open(OUT) as f:
            print_table(json.load(f), a.h)
        return
    os.makedirs(CACHE, exist_ok=True)

    with open(SPLIT) as f:
        sp = json.load(f)
    seeds = sorted(sp['train'])                     # the only seeds this script opens
    folds = make_folds(seeds)
    holt_params, lgbm_cfg = holt_parameters(), lgbm_settings()
    log('%d training seeds; folds %s' % (len(seeds), folds))
    res = {'part': 'train', 'train_seeds': seeds, 'folds': folds, 'horizons': list(C.HORIZONS),
           'levels': [LEVELS[0], LEVELS[-1]], 'warnable': {}, 'cells': {}}
    for mode in ('fifo', 'prio'):
        runs = [C.load_run('%s%03d' % (sp['prefixes'][mode], s)) for s in seeds]
        assert all(r['mode'] == mode for r in runs)
        idx = [[i for i, r in enumerate(runs) if r['seed'] in val] for val in folds]
        log('%s: %d runs, %d bursts, %.1f%% of the probes received' % (
            mode, len(runs), sum(r['bursts'] for r in runs),
            100 * np.mean([r['recv_s'].mean() for r in runs])))
        # What no predictor can exceed: bursts with a probe sent in the window and in hand in time.
        res['warnable'][mode] = {b: {str(h): list(map(sum, zip(*[C.warnable(r, h, b) for r in runs])))
                                     for h in C.HORIZONS} for b in C.BOUNDS}
        for name, (m, side) in CELLS.items():
            if m == mode:
                res['cells'][name] = run_cell(name, runs, side, C.HORIZONS, idx, holt_params, lgbm_cfg, a.refit)
        for name, (m, side) in ABLATION.items():
            if m == mode:
                res['cells'][name] = run_cell(name, runs, side, ABLATION_HORIZONS, idx, holt_params,
                                              lgbm_cfg, a.refit, baselines=False)
    with open(OUT, 'w') as f:
        json.dump(res, f, indent=1)
    log('wrote %s' % OUT)
    if a.freeze:
        freeze(res, holt_params, lgbm_cfg)
    print_table(res)


if __name__ == '__main__':
    main()
