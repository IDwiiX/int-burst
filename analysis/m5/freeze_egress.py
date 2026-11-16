#!/usr/bin/env python3
# Milestone 5, amendment of 2026-11-17 (data/m5-prereg.md): the FA-egress cell
# (fifo, arrival counter at the probe's egress), frozen before seed 200 or any
# fresh seed is recorded.
#   .venv/bin/python analysis/m5/freeze_egress.py
#       -> data/m5-thresholds-egress.json, data/m5-models/FAe_h10.txt, FAe_h25.txt
#   .venv/bin/python analysis/m5/freeze_egress.py --recorded
#       only if the seed-200 check failed (see below)
# Everything is as in freeze.py and is taken from data/m5-thresholds.json,
# which is only read: the same 27 seeds, the same folds, the same Holt and
# LightGBM settings, the same scorer and the same way of choosing thresholds.
# The one difference is the signal: no existing recording carries the egress
# counter, so it is interpolated from the readings at ingress
# (cells.egress_counter, egress_from='interp').
#
# --recorded: the fallback of the amendment. If the seed-200 check
# (score.py --seed200) fails, the interpolated counter is not what the changed
# program reads, and FA-egress is frozen instead on training seeds 261-280
# recorded with the changed program (fifo runs, the counter as read), with the
# same settings and 5 folds by seed over the kept ones:
#       -> data/m5-thresholds-egress-recorded.json, data/m5-models/FAe_rec_h*.txt
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import freeze as F  # noqa: E402
from freeze import C, CV, X  # noqa: E402

OUT = 'data/m5-thresholds-egress.json'
OUT_RECORDED = 'data/m5-thresholds-egress-recorded.json'
MIN_TRAIN = 10                                       # fewer kept training seeds: stop and ask
CELL, MODE, SIDE = 'FAe', 'fifo', 'egress'
# Campaign B: recorded with the changed program.
CAL = 200                                            # calibration, never scored
FRESH = list(range(231, 251))                        # 20 seeds, both transports
RESERVE = list(range(251, 261))                      # replace an excluded seed, in this order
TRAIN = list(range(261, 281))                        # recorded only if the seed-200 check fails
log = CV.log


def campaign_b_seeds():
    return [CAL] + FRESH + RESERVE + TRAIN


def freeze(views, seeds, fold_seeds, frozen, out_path, tag, note, signal):
    """Freeze the FA-egress cell on the given in-hand views (one per seed)."""
    folds = [[seeds.index(s) for s in fold] for fold in fold_seeds]
    holt, cfg = CV.holt_parameters(), CV.lgbm_settings()
    assert all(frozen['holt'][str(h)] == holt[h] and frozen['lgbm_settings'][str(h)] == cfg[h] for h in F.HORIZONS)
    import lightgbm
    import sklearn
    res = {
        'note': note, 'signal': signal,
        'scorer': frozen['scorer'], 'taken_from': {'file': F.OUT, 'sha256': F.sha256(F.OUT)},
        'seeds': seeds, 'folds': fold_seeds, 'horizons': list(F.HORIZONS), 'predictors': list(F.PREDICTORS),
        'primary_predictor': F.PREDICTORS[0],
        'calibration_seed': CAL, 'fresh_seeds': FRESH, 'reserve_seeds': RESERVE, 'fallback_training_seeds': TRAIN,
        'holt': frozen['holt'], 'ewma_alpha': CV.EWMA_ALPHA, 'lgbm_settings': frozen['lgbm_settings'],
        'versions': {'lightgbm': lightgbm.__version__, 'scikit-learn': sklearn.__version__, 'numpy': np.__version__},
        'cells': {CELL: {}}}
    for h in F.HORIZONS:
        out, booster, _ = F.freeze_cell(views, SIDE, h, folds, holt, cfg[h])
        path = '%s/%s_h%d.txt' % (F.MODELS, tag, h)
        out['lgbm'].update(model=path, model_sha256=F.save_model(booster, path))
        res['cells'][CELL][str(h)] = out
        log('%s h=%d: %s' % (CELL, h, ', '.join('%s %.6g (CV F1 %.3f)' % (
            p, out[p]['threshold'], out[p]['cv_f1']['lo']) for p in F.PREDICTORS)))
    with open(out_path, 'w') as f:
        json.dump(res, f, indent=1)
    log('wrote %s' % out_path)
    print('%-4s %3s %-10s %10s %8s %8s  %s' % ('cell', 'h', 'predictor', 'threshold', 'CV F1', 'CV F1 up', 'fold picks'))
    for h, out in res['cells'][CELL].items():
        for p in F.PREDICTORS:
            r = out[p]
            print('%-4s %3s %-10s %10.6g %8.3f %8.3f  %s' % (CELL, h, CV.LABEL[p], r['threshold'], r['cv_f1']['lo'],
                                                            r['cv_f1']['hi'], ' '.join('%.4g' % t for t in r['fold_thresholds'])))


def recorded_training_seeds(status):
    """Kept seeds among TRAIN. status: {seed: None, a reason, or 'missing'}."""
    missing = [s for s in TRAIN if status[s] == 'missing']
    if missing:
        raise ValueError('training seeds not recorded: %s' % missing)
    kept = [s for s in TRAIN if status[s] is None]
    if len(kept) < MIN_TRAIN:
        raise ValueError('only %d of %d training seeds can be used: stop and ask' % (len(kept), len(TRAIN)))
    return kept


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--recorded', action='store_true',
                    help='the fallback: freeze on recorded training seeds %d-%d' % (TRAIN[0], TRAIN[-1]))
    ap.add_argument('--force', action='store_true', help='overwrite the output')
    a = ap.parse_args()
    out_path = OUT_RECORDED if a.recorded else OUT
    if os.path.exists(out_path) and not a.force:
        sys.exit('%s exists: the thresholds are frozen' % out_path)
    with open(F.OUT) as f:
        frozen = json.load(f)
    if a.recorded:
        import score as S                            # here: score.py imports this module
        if not os.path.exists(S.SEED200_OUT + '.json') or json.load(open(S.SEED200_OUT + '.json'))['pass']:
            sys.exit('--recorded is only for a failed seed-200 check (%s.json)' % S.SEED200_OUT)
        prefixes = S.CAMPAIGNS['B']['prefixes']
        try:
            seeds = recorded_training_seeds({s: S.seed_status(s, prefixes) for s in TRAIN})
        except ValueError as e:
            sys.exit(str(e))
        views = []
        for s in seeds:
            p = '%s%03d' % (prefixes[MODE], s)
            S.program_check(C.s1_rows(p + '.csv'), MODE, changed=True)
            views.append(X.on_hand_clock(C.load_run(p, egress_from='read')))
        log('%s: %d recorded training runs loaded' % (MODE, len(views)))
        return freeze(views, seeds, CV.make_folds(seeds), frozen, out_path, CELL + '_rec',
                      'Milestone 5, FA-egress, fallback: the seed-200 check failed, so the cell is frozen on '
                      'training seeds recorded with the changed program. See the amendment of 2026-11-17 in '
                      'data/m5-prereg.md.',
                      'arrival counter at the probe\'s egress as the changed program reads it (arr_cnt + arr_since)')
    with open(CV.SPLIT) as f:
        sp = json.load(f)
    seeds = frozen['seeds']
    assert seeds == F.existing_seeds(sp)
    F.check_fresh(campaign_b_seeds() + frozen['fresh_seeds'] + frozen['reserve_seeds'], F.used_seeds('data'))
    views = [X.on_hand_clock(C.load_run('%s%03d' % (sp['prefixes'][MODE], s), egress_from='interp')) for s in seeds]
    log('%s: %d runs loaded' % (MODE, len(views)))
    freeze(views, seeds, frozen['folds'], frozen, out_path, CELL,
           'Milestone 5, FA-egress: frozen before seed 200 or any fresh seed is recorded. '
           'See the amendment of 2026-11-17 in data/m5-prereg.md.',
           'arrival counter at the probe\'s egress, interpolated from the readings at ingress '
           '(analysis/m4/cells.egress_counter, egress_from=interp)')


if __name__ == '__main__':
    main()
