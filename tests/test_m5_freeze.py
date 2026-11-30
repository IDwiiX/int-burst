#!/usr/bin/env python3
# Milestone 5 freeze (analysis/m5/freeze.py): which seeds the thresholds are
# chosen on, that the fresh seeds were never used, and one cell frozen end to
# end on small hand-made runs (thresholds, model file, the same scores after
# the model is read back).
#   .venv/bin/python tests/test_m5_freeze.py
import os
import sys
import tempfile

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, '..')
sys.path.insert(0, os.path.join(ROOT, 'analysis', 'm5'))
import freeze as F  # noqa: E402
from freeze import C, CV, X  # noqa: E402

# ---- seeds ------------------------------------------------------------------
sp = {'train': [105, 103], 'test': [101], 'excluded': {'102': 'prio: check_csv=fail'}}
assert F.existing_seeds(sp) == [101, 103, 105]                 # excluded seeds stay out
F.check_fresh([201, 202], {1, 2, 101})
for bad in ([130, 201], [201, 201]):
    try:
        F.check_fresh(bad, {1, 130})
        raise AssertionError('accepted %s' % bad)
    except ValueError:
        pass
# The registered fresh and reserve seeds against every run ever recorded here.
# Seeds of every run recorded outside Milestone 5. Milestone 5's own runs
# (data/m5-*, data/m5b-*, which includes m5b-cal2-*) use these seeds by design
# once recorded; score.py's seed selection checks those.
with tempfile.TemporaryDirectory() as _d:
    for _n in os.listdir(os.path.join(ROOT, 'data')):
        if _n.endswith('.run') and not _n.startswith(('m5-', 'm5b-')):
            os.symlink(os.path.join(ROOT, 'data', _n), os.path.join(_d, _n))
    used = F.used_seeds(_d)
assert {1, 40, 100, 101, 130} <= used
assert F.FRESH == list(range(201, 221)) and F.RESERVE == list(range(221, 231)) and not set(F.FRESH + F.RESERVE) & used
F.check_fresh(F.FRESH + F.RESERVE, used)

# ---- one cell on hand-made fifo runs ----------------------------------------
START, OFF = 1_000_000, 10**12


def run(n, bursts, seed):
    """Depth ramps by one packet per probe up to 30, holds, and ramps down; a
    probe waits depth / 750 s. Probes never overtake each other."""
    w = np.zeros(n)
    for at, hold in bursts:
        up = np.arange(1, 31)
        w[at:at + 30] = up
        w[at + 30:at + 30 + hold] = 30
        w[at + 30 + hold:at + 60 + hold] = up[::-1] - 1
    k = np.arange(n)
    qt = (w * 1e6 / 750).astype(np.int64)
    ingress = START + 2000 * k
    egress = ingress + 100 + qt
    g = pd.DataFrame({
        'probe_seq': k, 'flags': 0, 'qdepth': w.astype(int), 'qtime_us': qt, 'egress_ts_us': egress,
        'ingress_ts_us': ingress, 'arr_cnt': np.cumsum(np.where(np.diff(w, prepend=0) > 0, 2, 0)),
        'last_data_qdepth': 0, 'last_data_qtime_us': 0, 'last_data_ts_us': egress - 50,
        'send_ns': 1000 * (ingress - 300) + OFF, 'ktime_ns': 1000 * egress + 3_000_000 + OFF})
    return dict(C.prepare(g, n, 2.0, bsent_t0_ns=OFF), seed=seed)


runs = [run(2500, [(300, 80), (1100, 40), (1900, 120)], 1), run(2500, [(500, 60), (1500, 90)], 2),
        run(2500, [(200, 50), (900, 70), (1700, 30)], 3)]
assert [r['bursts'] for r in runs] == [3, 2, 3]
views = [X.on_hand_clock(r) for r in runs]
holt = {10: {'alpha': 0.5, 'beta': 0.3}}
cfg = {'num_leaves': 7, 'learning_rate': 0.1, 'rounds': 20}
res, booster, oof = F.freeze_cell(views, 'queue', 10, [[0], [1], [2]], holt, cfg)
assert len(oof) == 3 and all(len(s) == v['n'] for s, v in zip(oof, views))
# Out-of-fold scores given back in: the same thresholds, no refit of the folds.
res2, _, _ = F.freeze_cell(views, 'queue', 10, [[0], [1], [2]], holt, cfg, oof)
assert res2 == res
assert list(res) == ['lgbm', 'ewma_slope', 'holt']
for pred, r in res.items():
    assert len(r['fold_thresholds']) == 3 and set(r['cv_f1']) == {'lo', 'hi'} and set(r['all_f1']) == {'lo', 'hi'}
    assert 0.0 <= r['cv_f1']['lo'] <= 1.0
assert res['ewma_slope']['threshold'] in CV.LEVELS and res['holt']['threshold'] in CV.LEVELS
# On a clean ramp a level on the depth warns of every burst.
assert res['ewma_slope']['all_f1']['lo'] > 0.8 and res['holt']['all_f1']['lo'] > 0.8
# The frozen threshold is the best one on all runs under the in-hand scorer.
fc = CV.baseline_forecasts(views, 'queue', 10, holt)['holt']
f1 = lambda lvl: C.lag_f1([C.score(v, (f >= lvl) & up, 10, 'lo') for v, (f, up) in zip(views, fc)])
assert abs(f1(res['holt']['threshold']) - max(f1(l) for l in CV.LEVELS)) < 1e-12
assert abs(f1(res['holt']['threshold']) - res['holt']['all_f1']['lo']) < 1e-12

# ---- the model file gives the same scores, and alarms come from it ----------
with tempfile.TemporaryDirectory() as d:
    path = os.path.join(d, 'FQ_h10.txt')
    digest = F.save_model(booster, path)
    assert digest == F.sha256(path) and len(digest) == 64
    again = F.load_model(path)
    for v in views:
        a, b = F.model_scores(booster, v, 'queue'), F.model_scores(again, v, 'queue')
        assert np.array_equal(a, b) and np.isneginf(a[~v['recv_s']]).all()
    al = F.alarms(views[0], 'queue', 10, 'lgbm', res['lgbm']['threshold'], holt, again)
    assert np.array_equal(al, F.model_scores(booster, views[0], 'queue') >= res['lgbm']['threshold'])
al = F.alarms(views[0], 'queue', 10, 'holt', res['holt']['threshold'], holt)
assert np.array_equal(al, (fc[0][0] >= res['holt']['threshold']) & fc[0][1])

# ---- FA-egress (amendment of 2026-11-17): seeds of Campaign B, one cell -----
import freeze_egress as E  # noqa: E402
assert E.CAL == 200 and E.FRESH == list(range(231, 251)) and E.RESERVE == list(range(251, 261))
assert E.TRAIN == list(range(261, 281))
b = E.campaign_b_seeds()
assert len(b) == 51 and not set(b) & used and not set(b) & set(F.FRESH + F.RESERVE)
F.check_fresh(b + F.FRESH + F.RESERVE, used)
# The egress side goes through the same freeze: thresholds, model, alarms.
assert all(v['egress_from'] == 'interp' for v in views)
rese, be, _ = F.freeze_cell(views, 'egress', 10, [[0], [1], [2]], holt, cfg)
assert list(rese) == ['lgbm', 'ewma_slope', 'holt'] and rese['holt']['threshold'] in CV.LEVELS
fe = CV.baseline_forecasts(views, 'egress', 10, holt)['ewma_slope']
al = F.alarms(views[1], 'egress', 10, 'ewma_slope', rese['ewma_slope']['threshold'], holt)
assert np.array_equal(al, (fe[1][0] >= rese['ewma_slope']['threshold']) & fe[1][1])
assert F.model_scores(be, views[0], 'egress').shape == (views[0]['n'],)
# The fallback's training seeds: all recorded, and enough of them usable.
st = {s: None for s in E.TRAIN}
st[263] = 'fifo: check_csv=fail'
assert E.recorded_training_seeds(st) == [s for s in E.TRAIN if s != 263]
for bad in ({**st, 270: 'missing'}, {s: (None if s < 270 else 'x') for s in E.TRAIN}):
    try:
        E.recorded_training_seeds(bad)
        raise AssertionError('accepted')
    except ValueError:
        pass
print('ok')
