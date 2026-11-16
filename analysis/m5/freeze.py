#!/usr/bin/env python3
# Milestone 5, Step 1 (data/m5-prereg.md): thresholds and LightGBM models
# frozen before any fresh seed is recorded.
#   .venv/bin/python analysis/m5/freeze.py        # data/m5-thresholds.json, data/m5-models/
# Scorer: the in-hand clock of the Milestone 4 exploration
# (explore_inhand.on_hand_clock + cells.score): an alarm is placed at the time
# its report is in hand; it is a true positive if an onset falls within h x 2 ms
# after it, and it is dropped if it is in hand inside a burst.
# Data: ALL kept seeds of the Milestone 4 campaign (its training and its test
# seeds, 27 per transport; 102, 109 and 123 stay excluded).
# Per cell (FQ, FA, PQ, PA) and horizon (10, 25):
#   EWMA+slope, Holt   the level 1..64 with the best pooled F1 at the lower
#                      clock-offset bound on all seeds; Holt's parameters and
#                      the EWMA weight are Milestone 4's
#   LightGBM           "retargeted": fitted on the in-hand target (an onset
#                      within h after the report is in hand; rows in hand
#                      outside bursts), Milestone 3's frozen settings.
#                      Threshold: best pooled F1 of the out-of-fold scores
#                      (GroupKFold by seed, 5 folds) on all seeds. The model
#                      used on the fresh seeds is fitted on all 27 seeds and
#                      written to data/m5-models/<cell>_h<h>.txt.
# The folds' own picks and the out-of-fold F1 are recorded for information.
import argparse
import hashlib
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'm4'))
sys.path.insert(0, os.path.join(HERE, '..', 'ml'))
sys.path.insert(0, os.path.join(HERE, '..'))
import cells as C  # noqa: E402
import crossval as CV  # noqa: E402
import explore_inhand as X  # noqa: E402
from check_csv import read_kv  # noqa: E402

OUT = 'data/m5-thresholds.json'
MODELS = 'data/m5-models'
CACHE = 'build/m5'
HORIZONS = (10, 25)
PREDICTORS = ('lgbm', 'ewma_slope', 'holt')          # the first is the primary one
FRESH = list(range(201, 221))                        # 20 seeds, both transports
RESERVE = list(range(221, 231))                      # replace an excluded seed, in this order
log = CV.log


def existing_seeds(split):
    """Kept seeds of the Milestone 4 campaign: its training and its test seeds."""
    return sorted(int(s) for s in list(split['train']) + list(split['test']))


def used_seeds(data_dir):
    """Every seed a recorded run in data_dir was generated with (.run files)."""
    out = set()
    for name in os.listdir(data_dir):
        if name.endswith('.run'):
            kv = read_kv(os.path.join(data_dir, name))
            if kv and 'seed' in kv:
                out.add(int(kv['seed']))
    return out


def check_fresh(fresh, used):
    if len(set(fresh)) != len(fresh):
        raise ValueError('a fresh seed is listed twice')
    clash = sorted(set(fresh) & set(used))
    if clash:
        raise ValueError('seeds already used: %s' % clash)


def sha256(path):
    with open(path, 'rb') as f:
        return hashlib.sha256(f.read()).hexdigest()


def save_model(booster, path):
    booster.save_model(path)
    return sha256(path)


def load_model(path):
    import lightgbm as lgb
    return lgb.Booster(model_file=path)


def fit_model(views, side, h, cfg):
    """LightGBM on the views' clock: rows in hand outside bursts (lower bound)."""
    import models
    rows = [v['recv_s'] & ~v['in_burst_s']['lo'] for v in views]
    Xa = np.concatenate([C.features(v['sig'], side)[0][k] for v, k in zip(views, rows)])
    y = np.concatenate([C.target(v, h, 'lo')[k] for v, k in zip(views, rows)])
    return models.lgbm_fit(Xa, y, cfg)


def model_scores(booster, run, side):
    """Score per sample; -inf where the probe did not arrive."""
    import models
    s = np.full(run['n'], -np.inf)
    s[run['recv_s']] = models.lgbm_predict(booster, C.features(run['sig'], side)[0][run['recv_s']])
    return s


def alarms(run, side, h, pred, threshold, holt, booster=None):
    """Alarm series of one predictor at its frozen threshold."""
    if pred == 'lgbm':
        return model_scores(booster, run, side) >= threshold
    f, up = CV.baseline_forecasts([run], side, h, holt)[pred][0]
    return (f >= threshold) & up


def freeze_cell(views, side, h, folds, holt, cfg, oof=None):
    """(thresholds of the three predictors in one cell at one h, the LightGBM
    model fitted on all runs, the out-of-fold LightGBM scores per run).
    folds: run indices held out in each fold. oof: the out-of-fold scores, if
    already computed."""
    f1 = lambda counts: {b: C.lag_f1(counts[b]) for b in C.BOUNDS}
    entry = lambda levels, picks, t_all, o, at_all: {
        'threshold': levels[t_all], 'fold_thresholds': [levels[t] for t in picks], 'cv_f1': f1(o), 'all_f1': f1(at_all)}
    out = {}
    if oof is None:
        oof = CV.lgbm_oof(views, side, h, cfg, folds, [C.features(v['sig'], side)[0] for v in views])
    cand = CV.lgbm_candidates(views, oof)
    out['lgbm'] = dict(entry(cand, *CV.cross_validate(views, CV.lgbm_alarm(oof, cand), len(cand), h, folds)),
                       candidates=len(cand))
    for pred, fc in CV.baseline_forecasts(views, side, h, holt).items():
        fn = lambda i, t, fc=fc: (fc[i][0] >= CV.LEVELS[t]) & fc[i][1]
        out[pred] = entry(CV.LEVELS, *CV.cross_validate(views, fn, len(CV.LEVELS), h, folds))
    return out, fit_model(views, side, h, cfg), oof


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--force', action='store_true', help='overwrite %s' % OUT)
    a = ap.parse_args()
    if os.path.exists(OUT) and not a.force:
        sys.exit('%s exists: the thresholds are frozen' % OUT)
    with open(CV.SPLIT) as f:
        sp = json.load(f)
    seeds = existing_seeds(sp)
    check_fresh(FRESH + RESERVE, used_seeds('data'))
    fold_seeds = CV.make_folds(seeds)
    folds = [[seeds.index(s) for s in fold] for fold in fold_seeds]
    holt, cfg = CV.holt_parameters(), CV.lgbm_settings()
    os.makedirs(MODELS, exist_ok=True)
    os.makedirs(CACHE, exist_ok=True)
    import lightgbm
    import sklearn
    res = {
        'note': 'Milestone 5: frozen before any fresh seed is recorded. See data/m5-prereg.md.',
        'scorer': 'in-hand clock (analysis/m4/explore_inhand.on_hand_clock + cells.score), chosen at the lower offset bound',
        'seeds': seeds, 'folds': fold_seeds, 'horizons': list(HORIZONS), 'predictors': list(PREDICTORS),
        'primary_predictor': PREDICTORS[0], 'fresh_seeds': FRESH, 'reserve_seeds': RESERVE,
        'holt': {str(h): holt[h] for h in HORIZONS}, 'ewma_alpha': CV.EWMA_ALPHA,
        'lgbm_settings': {str(h): cfg[h] for h in HORIZONS},
        'versions': {'lightgbm': lightgbm.__version__, 'scikit-learn': sklearn.__version__, 'numpy': np.__version__},
        'cells': {}}
    for mode in ('fifo', 'prio'):
        views = [X.on_hand_clock(C.load_run('%s%03d' % (sp['prefixes'][mode], s))) for s in seeds]
        log('%s: %d runs loaded' % (mode, len(views)))
        for cell, (m, side) in CV.CELLS.items():
            if m != mode:
                continue
            res['cells'][cell] = {}
            for h in HORIZONS:
                cache = '%s/oof_%s_h%d.npz' % (CACHE, cell, h)
                cached = None
                if os.path.exists(cache):
                    z = np.load(cache)
                    cached = [z[str(v['seed'])] for v in views]
                out, booster, oof = freeze_cell(views, side, h, folds, holt, cfg[h], cached)
                if cached is None:
                    np.savez_compressed(cache, **{str(v['seed']): s for v, s in zip(views, oof)})
                path = '%s/%s_h%d.txt' % (MODELS, cell, h)
                out['lgbm'].update(model=path, model_sha256=save_model(booster, path))
                res['cells'][cell][str(h)] = out
                log('%s h=%d: %s' % (cell, h, ', '.join('%s %.6g (CV F1 %.3f)' % (
                    p, out[p]['threshold'], out[p]['cv_f1']['lo']) for p in PREDICTORS)))
    with open(OUT, 'w') as f:
        json.dump(res, f, indent=1)
    log('wrote %s' % OUT)
    print('%-4s %3s %-10s %10s %8s %8s  %s' % ('cell', 'h', 'predictor', 'threshold', 'CV F1', 'CV F1 up', 'fold picks'))
    for cell, by in res['cells'].items():
        for h, out in by.items():
            for p in PREDICTORS:
                r = out[p]
                print('%-4s %3s %-10s %10.6g %8.3f %8.3f  %s' % (cell, h, CV.LABEL[p], r['threshold'], r['cv_f1']['lo'],
                                                                r['cv_f1']['hi'], ' '.join('%.4g' % t for t in r['fold_thresholds'])))


if __name__ == '__main__':
    main()
