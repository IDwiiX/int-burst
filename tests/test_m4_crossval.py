#!/usr/bin/env python3
# Milestone 4 cross-validation (analysis/m4/crossval.py): folds by seed, the threshold
# choice, and that a fold is scored with a threshold chosen without it.
#   .venv/bin/python tests/test_m4_crossval.py
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'analysis', 'm4'))
import cells as C  # noqa: E402
import crossval as cv  # noqa: E402

# Folds: every seed held out once, the same folds on every call, sizes 4,4,3,3,3.
seeds = [103, 105, 107, 110, 112, 113, 114, 116, 117, 120, 121, 122, 124, 125, 126, 128, 129]
folds = cv.make_folds(seeds)
assert sorted(s for f in folds for s in f) == seeds and folds == cv.make_folds(list(reversed(seeds)))
assert sorted(len(f) for f in folds) == [3, 3, 3, 4, 4]
# The seeds of the split's training side, and none of its test side.
with open(os.path.join(HERE, '..', 'data', 'm4-split.json')) as f:
    sp = json.load(f)
assert sorted(sp['train']) == seeds and not set(sp['test']) & set(seeds)


def counts(alarms, in_time_alarms, bursts, in_time_bursts):
    return {'alarms': alarms, 'bursts': bursts, 'alarms_in_time': {0: in_time_alarms},
            'bursts_in_time': {0: in_time_bursts}}


# choose(): best pooled lag-adjusted F1 over the given runs; ties to the lower threshold.
table = [[counts(10, 2, 4, 2), counts(10, 2, 4, 2)],       # F1 = 2 * .2 * .5 / .7 = 0.286
         [counts(4, 2, 4, 2), counts(4, 2, 4, 2)],         # 0.5
         [counts(4, 2, 4, 2), counts(2, 2, 4, 2)],         # run 0: 0.5 (tie), run 1: 0.667
         [counts(0, 0, 4, 0), counts(0, 0, 4, 0)]]         # no alarm at all
assert cv.choose(table, [0]) == 1 and cv.choose(table, [1]) == 2 and cv.choose(table, [0, 1]) == 2


def fake_run(seed, onset_ms, x):
    """A run of 500 samples with one onset; x is the signal the alarm thresholds."""
    n = len(x)
    send = 2.0 * np.arange(n)
    return {'seed': seed, 'n': n, 'period_ms': 2.0, 'minutes': n * 2.0 / 60000.0, 'x': np.asarray(x, float),
            'recv_s': np.ones(n, dtype=bool), 'send_s': send, 'lag_s': np.full(n, 3.0),
            'onsets_ms': {b: np.array([onset_ms]) for b in C.BOUNDS},
            'ends_ms': {b: np.array([onset_ms + 100.0]) for b in C.BOUNDS},
            'in_burst_s': {b: (send >= onset_ms) & (send < onset_ms + 100.0) for b in C.BOUNDS}}


# Five runs where the signal reaches 5 just before the onset and stays below 3
# elsewhere: any threshold from 3 to 5 is perfect, 3 is picked (the lowest). In
# the sixth run noise reaches 4 all over, so only 5 is clean there.
def signal(noise):
    x = np.full(500, noise)
    x[::7] = 0.0
    x[291:299] = 5.0                                    # sent 18..4 ms before the onset at 600 ms; lag 3 ms
    return x


runs = [fake_run(100 + i, 600.0, signal(2.0)) for i in range(5)] + [fake_run(105, 600.0, signal(4.0))]
levels = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
alarm = lambda i, t: runs[i]['x'] >= levels[t]
fold_idx = [[0, 1], [2, 3], [4, 5]]
picks, t_all, oof, at_all = cv.cross_validate(runs, alarm, len(levels), 10, fold_idx)
# Folds without run 5 in training pick 3; the two with it in training pick 5,
# where every run is clean. Run 5 itself is scored at 3, the pick made without it.
assert [levels[t] for t in picks] == [5.0, 5.0, 3.0], picks
assert levels[t_all] == 5.0
assert oof['lo'][5]['alarms'] > 300 and oof['lo'][4]['alarms'] == 8 and oof['lo'][0]['alarms'] == 8
assert all(c['alarms'] == 8 and c['bursts_in_time'][0] == 1 for c in at_all['lo'])
s = cv.summarise(runs, levels, picks, t_all, oof, at_all)
assert s['threshold'] == 5.0 and s['fold_thresholds'] == [5.0, 5.0, 3.0]
assert s['all_training_seeds_at_frozen_threshold']['lo']['lag_f1'] == 1.0 and s['cv']['lo']['lag_f1'] < 0.5
assert s['cv_lag_f1_per_seed']['lo']['100'] == 1.0 and s['cv_lag_f1_per_seed']['lo']['105'] < 0.1
json.dumps(s)                                           # what goes into data/m4-cv.json

# LightGBM threshold candidates: levels at which 0.01% .. 30% of the rows
# outside bursts alarm; NaN (probe not received) never alarms.
sc = [np.linspace(0, 1, 500).astype(np.float32) for _ in runs]
sc[0][10] = np.nan
runs[0]['recv_s'][10] = False
cand = cv.lgbm_candidates(runs, sc)
assert cand == sorted(cand) and cand[-1] > 0.99
al = cv.lgbm_alarm(sc, cand)
outside = ~runs[1]['in_burst_s']['lo']
assert not al(0, 0)[10] and abs(al(1, 0)[outside].mean() - 0.3) < 0.01
assert al(1, len(cand) - 1)[outside].sum() <= 1

# Not applicable (SPEC.md, amendment of 2026-11-16): the fifo cells at h = 5 and
# 10. Nothing is chosen there, and the table says so with the ceiling.
assert [cv.not_applicable('fifo', h) for h in (5, 10, 25)] == [True, True, False]
assert not any(cv.not_applicable('prio', h) for h in (5, 10, 25))
z = np.zeros(500)
fifo_runs = [dict(r, mode='fifo', sig={'W': z, 'delay': z, 'V': z, 'rate': z}) for r in runs]
out = cv.run_cell('FQ', fifo_runs, 'queue', (5, 10), fold_idx, None, None, False)     # nothing is fitted
assert out == {p_: {'5': {'na': cv.NA}, '10': {'na': cv.NA}} for p_ in cv.PREDICTORS}
assert cv.run_cell('FA-rate', fifo_runs, 'rate', (10,), fold_idx, None, None, False, baselines=False) == {
    'lgbm': {'10': {'na': cv.NA}}}
res = {'warnable': {'fifo': {'lo': {'10': [2, 540]}, 'hi': {'10': [0, 540]}}},
       'cells': {'FQ': out, 'FA': {}, 'PQ': {'ewma_slope': {'10': dict(s, threshold=20.0)}}, 'PA': {},
                 'FA-rate': {}, 'PA-rate': {}}}
lines = cv.table_rows(res, 10, 'lo')
assert len(lines) == 4 and lines[0].endswith('n/a (no in-time warning possible); ceiling 2 of 540 bursts'), lines
assert cv.table_rows(res, 10, 'hi')[2].endswith('ceiling 0 of 540 bursts')
cols = lines[3].split()
assert cols[:3] == ['PQ', 'EWMA+slope', '20'] and len(cols) == 10 and float(cols[7]) > 0      # the lead prints

# H3's better baseline per cell and horizon: the higher cross-validated
# lag-adjusted F1 at the lower bound; none where the cell is not applicable.
cvf1 = lambda v: {'cv': {'lo': {'lag_f1': v}}}
res2 = {'cells': {c: {'ewma_slope': {'10': cvf1(0.70), '25': cvf1(0.80)}, 'holt': {'10': cvf1(0.72), '25': cvf1(0.80)},
                      'lgbm': {'10': cvf1(0.9), '25': cvf1(0.9)}} for c in ('PQ', 'PA')}}
for c in ('FQ', 'FA'):
    res2['cells'][c] = {'ewma_slope': {'10': {'na': cv.NA}, '25': cvf1(0.5)}, 'holt': {'10': {'na': cv.NA}, '25': cvf1(0.4)},
                        'lgbm': {'10': {'na': cv.NA}, '25': cvf1(0.6)}}
assert cv.better_baselines(res2) == {'FQ': {'25': 'ewma_slope'}, 'FA': {'25': 'ewma_slope'},
                                     'PQ': {'10': 'holt', '25': 'ewma_slope'},      # a tie goes to EWMA+slope
                                     'PA': {'10': 'holt', '25': 'ewma_slope'}}

# The settings this script reads: Milestone 3's LightGBM per h and Phase 1's Holt.
os.chdir(os.path.join(HERE, '..'))
assert cv.lgbm_settings() == {5: {'num_leaves': 63, 'learning_rate': 0.05, 'rounds': 62},
                              10: {'num_leaves': 63, 'learning_rate': 0.05, 'rounds': 149},
                              25: {'num_leaves': 63, 'learning_rate': 0.1, 'rounds': 64}}
assert cv.holt_parameters() == {5: {'alpha': 0.7, 'beta': 0.5}, 10: {'alpha': 0.5, 'beta': 0.3},
                                25: {'alpha': 0.5, 'beta': 0.2}}
print('ok')
