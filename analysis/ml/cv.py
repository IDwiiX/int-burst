#!/usr/bin/env python3
# Milestone 3, Phase C: cross-validation on the training runs of the split.
# The test runs are never read here.
#   .venv/bin/python analysis/ml/cv.py --models logreg,lgbm,gru   # out-of-fold scores -> build/ml/
#   .venv/bin/python analysis/ml/cv.py --perm                     # LightGBM permutation importance
#   .venv/bin/python analysis/ml/cv.py --summary --freeze         # data/m3-cv.json, analysis/ml/frozen.json
#
# Scheme: GroupKFold by run, 5 folds. A model sees a validation run only when
# scoring it, so every training run gets out-of-fold (OOF) scores.
#   logreg  grid over C; scaler fitted on the training fold
#   lgbm    grid over num_leaves x learning_rate; early stopping on N_STOP_RUNS
#           runs held out inside the training fold (never the validation fold)
#   gru     one multi-horizon GRU on the raw last-32-sample window (gru.py)
# Per horizon h the grid point with the best OOF PR-AUC is kept. Its alarm
# threshold maximises the pooled event-based F1 of analyze.score on the OOF
# scores, so the CV F1 of a model is slightly optimistic; the baselines have
# nothing tuned. The frozen number of LightGBM rounds / GRU epochs is the median
# over folds of the early-stopping result.
import argparse
import json
import os
import pickle
import sys
import time

import numpy as np
from sklearn.model_selection import GroupKFold

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import metrics as M  # noqa: E402
import models  # noqa: E402
from features import (FEATURE_NAMES, HORIZONS, K, LAGS, MERGE, Q, RAW, load_part,  # noqa: E402
                      stack, unstack)

CACHE = 'build/ml'
N_FOLDS, N_STOP_RUNS = 5, 4
MODELS = ('logreg', 'lgbm', 'gru')
LABEL = {'threshold': 'threshold', 'ewma_slope': 'EWMA+slope', 'logreg': 'logistic',
         'lgbm': 'LightGBM', 'gru': 'GRU'}


def log(msg):
    print('[%s] %s' % (time.strftime('%H:%M:%S'), msg), flush=True)


def make_folds(g):
    """Row indices per fold: train (= fit + stop) and val. `stop` holds the rows
    of N_STOP_RUNS training-fold runs, used only for early stopping."""
    folds = []
    for f, (tr, va) in enumerate(GroupKFold(N_FOLDS).split(np.zeros(len(g)), groups=g)):
        stop_runs = np.sort(np.random.default_rng(f).choice(np.unique(g[tr]), N_STOP_RUNS,
                                                            replace=False))
        stop = np.isin(g[tr], stop_runs)
        folds.append({'train': tr, 'val': va, 'fit': tr[~stop], 'stop': tr[stop],
                      'val_runs': np.unique(g[va]), 'stop_runs': stop_runs})
    return folds


def pick(oof, y, grid):
    """Best grid point per h by OOF PR-AUC. oof[(h, i)]: pooled scores."""
    table, best = [], {}
    for h in HORIZONS:
        aps = [models.auc_pr(y[h], oof[h, i]) for i in range(len(grid))]
        best[h] = int(np.argmax(aps))
        table += [{'h': h, 'config': grid[i], 'pr_auc': aps[i]} for i in range(len(grid))]
    return table, best


def cv_logreg(X, y, folds):
    from joblib import Parallel, delayed
    from threadpoolctl import threadpool_limits
    grid = models.LOGREG_GRID
    oof = {(h, i): np.full(len(X), np.nan, dtype=np.float32)
           for h in HORIZONS for i in range(len(grid))}
    iters = {k: [] for k in oof}
    for fi, f in enumerate(folds):
        sc = models.scaler_fit(X[f['train']])
        Xs, Xv = sc.transform(X[f['train']]), sc.transform(X[f['val']])

        def one(h, i):
            clf = models.logreg_fit_scaled(Xs, y[h][f['train']], grid[i])
            return h, i, clf.predict_proba(Xv)[:, 1], int(clf.n_iter_[0])
        # Four fits at a time with two BLAS threads each: more threads than cores
        # made single folds take many minutes.
        with threadpool_limits(limits=2):
            done = Parallel(n_jobs=4, prefer='threads')(
                delayed(one)(h, i) for h in HORIZONS for i in range(len(grid)))
        for h, i, p, n in done:
            oof[h, i][f['val']] = p
            iters[h, i].append(n)
        log('logreg fold %d done' % fi)
    table, best = pick(oof, y, grid)
    for row in table:
        row['lbfgs_iterations'] = iters[row['h'], grid.index(row['config'])]
    return {'oof': {h: oof[h, best[h]] for h in HORIZONS},
            'config': {h: dict(grid[best[h]]) for h in HORIZONS}, 'grid': table}


def cv_lgbm(X, y, folds):
    import lightgbm as lgb
    grid = models.LGBM_GRID
    oof = {(h, i): np.full(len(X), np.nan, dtype=np.float32)
           for h in HORIZONS for i in range(len(grid))}
    iters = {k: [] for k in oof}
    gain = {k: [] for k in oof}
    for fi, f in enumerate(folds):
        h0 = HORIZONS[0]
        dfit = lgb.Dataset(X[f['fit']], label=y[h0][f['fit']], feature_name=list(FEATURE_NAMES))
        dstop = lgb.Dataset(X[f['stop']], label=y[h0][f['stop']], reference=dfit)
        Xv = X[f['val']]
        for h in HORIZONS:
            dfit.set_label(y[h][f['fit']])
            dstop.set_label(y[h][f['stop']])
            for i, cfg in enumerate(grid):
                t = time.time()
                b = models.lgbm_fit_early(dfit, dstop, cfg, y[h][f['fit']])
                oof[h, i][f['val']] = models.lgbm_predict(b, Xv)
                iters[h, i].append(int(b.best_iteration))
                gain[h, i].append(b.feature_importance('gain', iteration=b.best_iteration))
                b.save_model('%s/lgbm_h%d_c%d_f%d.txt' % (CACHE, h, i, fi))
                log('lgbm fold %d h=%d %s: %d rounds, stop-AP %.4f, val-AP %.4f, %.0f s' % (
                    fi, h, cfg, b.best_iteration, b.best_score['valid_0']['average_precision'],
                    models.auc_pr(y[h][f['val']], oof[h, i][f['val']]), time.time() - t))
    table, best = pick(oof, y, grid)
    for row in table:
        row['rounds_per_fold'] = iters[row['h'], grid.index(row['config'])]
    return {'oof': {h: oof[h, best[h]] for h in HORIZONS},
            'config': {h: dict(grid[best[h]], rounds=int(np.median(iters[h, best[h]])))
                       for h in HORIZONS},
            'grid': table, 'best_index': best,
            'gain': {h: np.mean(gain[h, best[h]], axis=0) for h in HORIZONS}}


def cv_gru(win, Y, folds):
    import gru
    oof = np.full(Y.shape, np.nan, dtype=np.float32)
    epochs, hist = [], []
    for fi, f in enumerate(folds):
        t = time.time()
        net, best_epoch, curve = gru.fit(win, Y, f['fit'], gru.CONFIG, stop_idx=f['stop'], log=log)
        oof[f['val']] = gru.predict(net, win, f['val'])
        epochs.append(best_epoch)
        hist.append(curve)
        log('gru fold %d: best epoch %d, %.0f s' % (fi, best_epoch, time.time() - t))
    cfg = dict(gru.CONFIG, epochs=int(np.median(epochs)))
    return {'oof': {h: oof[:, j] for j, h in enumerate(HORIZONS)},
            'config': {h: cfg for h in HORIZONS},
            'grid': [{'config': gru.CONFIG, 'best_epoch_per_fold': epochs,
                      'stop_ap_per_epoch': hist}]}


def windows(runs):
    """Inputs for the GRU: the four raw channels of every sample of every run,
    and for each out-of-burst row its position and the start of its run."""
    cols = [FEATURE_NAMES.index(c + '_lag0') for c in RAW]
    raw = np.concatenate([r['X'][:, cols] for r in runs])
    off = np.cumsum([0] + [len(r['q']) for r in runs])
    pos = np.concatenate([off[i] + np.flatnonzero(~r['in_burst']) for i, r in enumerate(runs)])
    start = np.concatenate([np.full(int((~r['in_burst']).sum()), off[i])
                            for i, r in enumerate(runs)])
    return {'raw': raw, 'pos': pos, 'start': start}


def permutation(X, y, folds, res):
    """Drop in OOF PR-AUC when a feature (or a block of 20 lags) is shuffled
    within the validation fold, averaged over folds. One shuffle per feature."""
    import lightgbm as lgb
    groups = {c + '_lags': [FEATURE_NAMES.index('%s_lag%d' % (c, j)) for j in range(LAGS)]
              for c in RAW}
    out = {}
    for h in HORIZONS:
        drops = np.zeros((len(folds), len(FEATURE_NAMES)))
        gdrops = np.zeros((len(folds), len(groups)))
        for fi, f in enumerate(folds):
            b = lgb.Booster(model_file='%s/lgbm_h%d_c%d_f%d.txt' % (CACHE, h, res['best_index'][h], fi))
            Xv, yv = X[f['val']].copy(), y[h][f['val']]
            base = models.auc_pr(yv, b.predict(Xv))
            rng = np.random.default_rng(1000 * h + fi)
            for j in range(Xv.shape[1]):
                col = Xv[:, j].copy()
                Xv[:, j] = col[rng.permutation(len(col))]
                drops[fi, j] = base - models.auc_pr(yv, b.predict(Xv))
                Xv[:, j] = col
            for gi, cols in enumerate(groups.values()):
                block = Xv[:, cols].copy()
                Xv[:, cols] = block[rng.permutation(len(block))]
                gdrops[fi, gi] = base - models.auc_pr(yv, b.predict(Xv))
                Xv[:, cols] = block
            log('permutation h=%d fold %d done (base AP %.4f)' % (h, fi, base))
        out[h] = {'features': dict(zip(FEATURE_NAMES, drops.mean(axis=0).tolist())),
                  'lag_blocks': dict(zip(groups, gdrops.mean(axis=0).tolist()))}
    return out


def cache(name):
    return '%s/cv_%s.pkl' % (CACHE, name)


def summarise(runs, g, folds, freeze):
    names = [r['name'] for r in runs]
    rows = []
    frozen_models, grids = {}, {}

    def add(model, h, alarms, extra):
        m = M.evaluate(runs, alarms, h)
        f1s = []
        for f in folds:
            sub = M.evaluate([runs[i] for i in f['val_runs']], [alarms[i] for i in f['val_runs']], h)
            f1s.append(sub['f1'])
        rows.append(dict({'model': model, 'h': h}, **extra, **m, f1_per_fold=f1s))

    for h in HORIZONS:
        for b in M.BASELINES:
            add(b, h, [M.baseline_alarms(r, h)[b] for r in runs], {'pr_auc': None, 'threshold': None})
    for name in MODELS:
        if not os.path.exists(cache(name)):
            log('no out-of-fold scores for %s, skipped' % name)
            continue
        with open(cache(name), 'rb') as fh:
            res = pickle.load(fh)
        grids[name] = res['grid']
        frozen_models[name] = {}
        for h in HORIZONS:
            scores = unstack(runs, res['oof'][h])
            thr, _, _ = M.choose_threshold(runs, scores, h)
            add(name, h, [np.nan_to_num(s, nan=-np.inf) >= thr for s in scores],
                {'pr_auc': M.sample_pr_auc(runs, scores, h), 'threshold': thr})
            frozen_models[name][str(h)] = dict(res['config'][h], threshold=thr)

    out = {'part': 'train', 'runs': names, 'horizons': list(HORIZONS),
           'folds': [[names[i] for i in f['val_runs']] for f in folds],
           'early_stopping_runs': [[names[i] for i in f['stop_runs']] for f in folds],
           'rows': rows, 'grids': grids}
    if os.path.exists(cache('lgbm')):
        with open(cache('lgbm'), 'rb') as fh:
            gain = pickle.load(fh)['gain']
        imp = {str(h): {'gain': dict(zip(FEATURE_NAMES, (gain[h] / gain[h].sum()).tolist()))}
               for h in HORIZONS}
        if os.path.exists(cache('perm')) and os.path.getsize(cache('perm')):
            with open(cache('perm'), 'rb') as fh:
                perm = pickle.load(fh)
            for h in HORIZONS:
                imp[str(h)]['permutation'] = perm[h]['features']
                imp[str(h)]['permutation_lag_blocks'] = perm[h]['lag_blocks']
        out['lgbm_importance'] = imp
    with open('data/m3-cv.json', 'w') as fh:
        json.dump(out, fh, indent=1)
    print_table(rows)
    log('wrote data/m3-cv.json')

    if freeze:
        import lightgbm
        import sklearn
        frozen = {
            'note': 'Chosen on the 27 training runs only (analysis/ml/cv.py). Do not edit '
                    'after the test evaluation.',
            'labels': {'Q': Q, 'k': K, 'merge': MERGE, 'hop': 's1'},
            'horizons': list(HORIZONS),
            'features': list(FEATURE_NAMES),
            'baselines': {'threshold': {'thr': M.THR}, 'ewma_slope': {'alpha': M.ALPHA}},
            'cv': {'scheme': 'GroupKFold by run', 'folds': N_FOLDS,
                   'selection': 'out-of-fold PR-AUC per h',
                   'threshold_rule': 'max pooled event-based F1 on out-of-fold scores, alarm = score >= threshold'},
            'fixed': {'logreg': {'class_weight': 'balanced', 'max_iter': 300, 'scaling': 'StandardScaler on training rows'},
                      'lgbm': dict(models.LGBM_FIXED, scale_pos_weight='negatives / positives of the training rows')},
            'models': frozen_models,
            'versions': {'scikit-learn': sklearn.__version__, 'lightgbm': lightgbm.__version__,
                         'numpy': np.__version__},
        }
        if 'gru' in frozen_models:
            import torch
            frozen['versions']['torch'] = torch.__version__
        with open(os.path.join(HERE, 'frozen.json'), 'w') as fh:
            json.dump(frozen, fh, indent=1)
        log('wrote analysis/ml/frozen.json')


def print_table(rows):
    f = lambda v, p='%.3f': '-' if v is None else p % v
    print('%2s %-11s %6s %7s %6s %6s %6s %9s %9s %8s %8s %9s' % (
        'h', 'model', 'PR-AUC', 'alarms', 'prec', 'recall', 'F1', 'alarm/min', 'lead(smp)',
        'in-time', 'in-t/all', 'lead-lag'))
    for r in rows:
        print('%2d %-11s %6s %7d %6s %6s %6s %9.1f %9s %8s %8s %9s' % (
            r['h'], LABEL[r['model']], f(r['pr_auc']), r['alarms'], f(r['precision']),
            f(r['recall']), f(r['f1']), r['alarms_per_min'], f(r['lead_mean_samples'], '%.1f'),
            f(r['in_time_share_predicted']), f(r['in_time_share_bursts']),
            f(r['lead_after_lag_median'], '%.1f')))
    print('in-time: share of predicted bursts whose alarm report is in hand before the onset '
          'probe is sent; in-t/all: same over all bursts; lead-lag: median lead after lag, samples')
    print('%2s %-11s %s' % ('h', 'model', '  '.join('P@L=%-2d R@L=%-2d' % (L, L) for L in M.REQUIRED)))
    for r in rows:
        by = {int(k): v for k, v in r['by_required_lead'].items()}
        print('%2d %-11s %s' % (r['h'], LABEL[r['model']], '  '.join(
            '%6s %6s' % (f(by[L]['precision']), f(by[L]['recall'])) for L in M.REQUIRED)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--models', default='', help='comma-separated: logreg,lgbm,gru')
    ap.add_argument('--perm', action='store_true', help='LightGBM permutation importance')
    ap.add_argument('--summary', action='store_true', help='thresholds, metrics, data/m3-cv.json')
    ap.add_argument('--freeze', action='store_true', help='with --summary: write frozen.json')
    a = ap.parse_args()
    os.makedirs(CACHE, exist_ok=True)

    runs = load_part('train')
    X, g, y = stack(runs)
    win = windows(runs)
    for r in runs:
        del r['X']
    folds = make_folds(g)
    log('%d training runs, %d out-of-burst rows, %d features; positives %s' % (
        len(runs), len(X), X.shape[1], {h: int(y[h].sum()) for h in HORIZONS}))
    for fi, f in enumerate(folds):
        log('fold %d: val runs %s, early-stopping runs %s' % (
            fi, [os.path.basename(runs[i]['name']) for i in f['val_runs']],
            [os.path.basename(runs[i]['name']) for i in f['stop_runs']]))

    for name in [m for m in a.models.split(',') if m]:
        t = time.time()
        if name == 'logreg':
            res = cv_logreg(X, y, folds)
        elif name == 'lgbm':
            res = cv_lgbm(X, y, folds)
        elif name == 'gru':
            res = cv_gru(win, np.column_stack([y[h] for h in HORIZONS]), folds)
        else:
            sys.exit('unknown model %s' % name)
        res['seconds'] = time.time() - t
        with open(cache(name), 'wb') as fh:
            pickle.dump(res, fh)
        log('%s: %.0f s; chosen %s' % (name, res['seconds'], res['config']))
    if a.perm:
        with open(cache('lgbm'), 'rb') as fh:
            res = pickle.load(fh)
        perm = permutation(X, y, folds, res)
        with open(cache('perm'), 'wb') as fh:
            pickle.dump(perm, fh)
    if a.summary:
        summarise(runs, g, folds, a.freeze)


if __name__ == '__main__':
    main()
