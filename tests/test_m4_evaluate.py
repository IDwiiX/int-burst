#!/usr/bin/env python3
# The Milestone 4 test evaluation (analysis/m4/evaluate_m4.py): per-seed
# metrics, the paired bootstrap, shifted fifo onsets, and which comparisons
# make which verdict. Made-up counts; no recording is read.
#   .venv/bin/python tests/test_m4_evaluate.py
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'analysis', 'm4'))
import cells as C  # noqa: E402
import crossval as CV  # noqa: E402
import evaluate_m4 as E  # noqa: E402


def counts(alarms, in_alarms, bursts, predicted, in_bursts, leads=None):
    return {'alarms': alarms, 'bursts': bursts, 'predicted': predicted, 'tp_alarms': in_alarms,
            'alarms_in_time': {0: in_alarms}, 'bursts_in_time': {0: in_bursts},
            'lead': [], 'lead_after_lag': list(leads if leads is not None else [5.0] * predicted),
            'first_alarm': [], 'episodes': min(alarms, 3), 'minutes': 1.5}


# ---- per-seed metrics and when they do not exist ----------------------------
m = E.seed_metrics(counts(10, 5, 4, 3, 2, leads=[1.0, 7.0, -2.0]))
assert m['lag_precision'] == 0.5 and m['lag_recall'] == 0.5 and m['lag_f1'] == 0.5
assert abs(m['in_time_share'] - 2 / 3) < 1e-12 and m['lead_after_lag_ms'] == 1.0
m = E.seed_metrics(counts(0, 0, 4, 0, 0))                 # bursts but no alarm: F1 is 0
assert m['lag_f1'] == 0.0 and m['lag_precision'] is None and m['in_time_share'] is None
assert m['lead_after_lag_ms'] is None
assert E.seed_metrics(counts(9, 0, 4, 2, 0))['lag_f1'] == 0.0      # alarms, none in time
m = E.seed_metrics(counts(3, 0, 0, 0, 0))                 # no burst in the seed: no F1
assert m['lag_f1'] is None and m['lag_precision'] == 0.0

assert E.minus({1: 0.5, 2: None, 3: 1.0}, {1: 0.25, 2: 0.1, 3: None}) == {1: 0.25, 2: None, 3: None}

# ---- paired bootstrap -------------------------------------------------------
d = {s: v for s, v in zip(range(10), [0.3, 0.2, 0.4, 0.1, 0.5, 0.3, 0.2, 0.4, 0.3, 0.25])}
r = E.paired_ci(d, '>')
assert r['n'] == 10 and abs(r['mean'] - 0.295) < 1e-12 and 0 < r['ci'][0] < r['mean'] < r['ci'][1] < 0.5
assert r['supported'] and r == E.paired_ci(d, '>')                 # same seeds, same interval
assert not E.paired_ci(d, '<')['supported']                        # the wrong side
assert E.paired_ci({s: -v for s, v in d.items()}, '<')['supported']
mixed = {s: v for s, v in zip(range(10), [0.3, -0.4, 0.2, -0.1, 0.5, -0.3, 0.1, -0.2, 0.3, -0.25])}
r = E.paired_ci(mixed, '>')
assert r['ci'][0] < 0 < r['ci'][1] and not r['supported']
# Seeds without the metric are left out; fewer than 5 cannot support anything.
few = {0: 0.3, 1: 0.2, 2: 0.4, 3: 0.5, 4: None, 5: None}
r = E.paired_ci(few, '>')
assert r['n'] == 4 and r['ci'][0] > 0 and not r['supported']
assert E.paired_ci({0: None}, '>') == {'n': 0, 'mean': None, 'ci': None, 'side': '>', 'supported': False}
# The interval of a constant difference is that constant.
assert np.allclose(E.paired_ci({s: 0.2 for s in range(6)}, '>')['ci'], [0.2, 0.2])

# ---- fifo onsets moved by the seed's shift ----------------------------------
run = lambda seed, on: {'seed': seed, 'onsets_bg_ms': np.array(on, dtype=float),
                        'onsets_ms': {b: np.array(on, dtype=float) + 7.0 for b in C.BOUNDS},
                        'in_burst_s': {b: np.zeros(3, dtype=bool) for b in C.BOUNDS}}
fifo = [run(1, [100, 500, 900]), run(2, [100, 500]), run(3, [300])]
prio = [run(1, [103, 501, 906]), run(2, [98, 504]), run(3, [400])]         # seed 3: nothing within 20 ms
sh = E.seed_shifts(fifo, prio)
assert sh == {1: 3.0, 2: 1.0, 3: 2.0}, sh                 # seed 3 takes the median of the others
moved = E.shifted(fifo[0], sh[1])
assert list(moved['onsets_ms']['lo']) == [110.0, 510.0, 910.0] and list(fifo[0]['onsets_ms']['lo']) == [107.0, 507.0, 907.0]
assert moved['in_burst_s'] is fifo[0]['in_burst_s']       # the labels do not move

# ---- comparisons and verdicts on made-up counts -----------------------------
seeds = list(range(201, 211))
rng = np.random.default_rng(1)


def cell_counts(in_alarms, in_bursts, lead):
    return {s: counts(40, in_alarms + int(rng.integers(0, 3)), 30, 28, in_bursts + int(rng.integers(0, 2)),
                      leads=[lead + float(rng.normal(0, 0.5))] * 28) for s in seeds}


# prio beats fifo; the arrival side leads longer with lower precision; LightGBM
# gains more on the arrival side; the arrival gain is larger in prio.
level = {'FQ': (10, 12, 4.0), 'FA': (3, 6, 8.0), 'PQ': (24, 24, 10.0), 'PA': (16, 27, 14.0)}
bonus = {('FQ', 'lgbm'): 0, ('FA', 'lgbm'): 4, ('PQ', 'lgbm'): 0, ('PA', 'lgbm'): 5}
cn = {}
for cell, (mode, side) in {**CV.CELLS, **CV.ABLATION}.items():
    for h in E.horizons_of(cell):
        if CV.not_applicable(mode, h):
            continue
        for pred in E.predictors_of(cell):
            a, bst, lead = level.get(cell, (5, 5, 1.0))
            for name in (('own', 'shifted') if cell == 'FQ' else ('own',)):
                for b in C.BOUNDS:
                    cn[cell, pred, h, name, b] = cell_counts(a + bonus.get((cell, pred), 0), bst, lead)
assert ('FQ', 'lgbm', 10, 'own', 'lo') not in cn and ('FQ', 'lgbm', 25, 'shifted', 'hi') in cn
assert ('PA-rate', 'lgbm', 10, 'own', 'lo') in cn and ('FA-rate', 'lgbm', 10, 'own', 'lo') not in cn
ceil = {}
for mode, name, share in (('fifo', 'own', {5: 0, 10: 0, 25: 29}), ('fifo', 'shifted', {5: 0, 10: 1, 25: 29}),
                          ('prio', 'own', {5: 29, 10: 29, 25: 30})):
    for h in C.HORIZONS:
        for b in C.BOUNDS:
            ceil[mode, name, h, b] = {s: (share[h] - (s % 2 if share[h] > 5 else 0), 30) for s in seeds}

better = {c: {'10': 'ewma_slope', '25': 'holt'} for c in CV.CELLS}      # frozen on the training seeds
comps = E.comparisons(cn, ceil, better)
by = lambda hyp: [r for r in comps if r['hypothesis'] == hyp]
assert len(by('H1 ceiling')) == 3 * 2 * 2                 # h x fifo onsets x bound
assert len(by('H1 predictors')) == 3 * 2 * 2 * 2          # predictor x metric x fifo onsets x bound
assert len(by('H2')) == 3 * 2 * 3 * 2                     # (transport, h) x bound x predictor x metric
assert len(by('H3')) == 3 * 2 and len(by('H4')) == 3 * 2
assert {r['h'] for r in by('H1 predictors')} == {25} and {r['h'] for r in by('H4')} == {25}
assert {(r['transport'], r['h']) for r in by('H2')} == {('prio', 10), ('prio', 25), ('fifo', 25)}
assert all(r['n'] == 10 and len(r['per_seed']) == 10 for r in comps)
c10 = [r for r in by('H1 ceiling') if r['h'] == 10]
assert all(r['supported'] and r['mean'] > 0.9 for r in c10)
c25 = [r for r in by('H1 ceiling') if r['h'] == 25]
assert all(abs(r['mean'] - 1 / 30) < 1e-9 for r in c25)                     # 30 or 29 against 29 or 28
assert all(r['side'] == ('<' if 'precision' in r['what'] else '>') for r in comps)
# H3 uses the frozen better baseline of each cell and horizon, whatever the evaluated seeds say.
assert all(r['better_baseline'] == {'queue': better['PQ'][str(r['h'])], 'arrival': better['PA'][str(r['h'])]}
           for r in by('H3'))
cn3 = dict(cn)
cn3['PQ', 'ewma_slope', 25, 'own', 'lo'] = {s: counts(40, 39, 30, 30, 30) for s in seeds}    # EWMA wins on these seeds
h3 = lambda rows: [r for r in rows if r['hypothesis'] == 'H3' and r['h'] == 25 and r['transport'] == 'prio'
                   and r['bound'] == 'lo'][0]
assert h3(E.comparisons(cn3, ceil, better))['mean'] == h3(comps)['mean']    # still measured against Holt
other = {c: {'10': 'ewma_slope', '25': 'ewma_slope'} for c in CV.CELLS}
assert h3(E.comparisons(cn3, ceil, other))['mean'] != h3(comps)['mean']

share = E.pq_in_time(cn)
assert set(share) == {'10', '25'} and all(v['lo'] > 0.5 for v in share['10'].values())
v = E.verdicts(comps, share)
assert list(v) == ['H1 ceiling (h = 10)', 'H1 PQ in-time share >= 50% (h = 10)', 'H1 predictors (h = 25)',
                   'H2 (prio, h = 10)', 'H2 (prio, h = 25)', 'H2 (fifo, h = 25)',
                   'H3 (prio, h = 10)', 'H3 (prio, h = 25)', 'H3 (fifo, h = 25)', 'H4 (h = 25)'], list(v)
assert all(x['supported'] for k, x in v.items() if not k.startswith('H3')), v
# Per predictor for H1's two predictor verdicts, H2 and H4; not for the ceiling and H3.
with_pred = [k for k, x in v.items() if 'per_predictor' in x]
assert with_pred == [k for k in v if k not in ('H1 ceiling (h = 10)',) and not k.startswith('H3')]
assert all(set(v[k]['per_predictor']) == set(CV.PREDICTORS) for k in with_pred)
# One predictor failing at one bound takes its verdict with it, and only that one.
broken = [dict(r, supported=False) if r['hypothesis'] == 'H4' and r['predictor'] == 'holt' and r['bound'] == 'hi'
          else r for r in comps]
v2 = E.verdicts(broken, share)
assert v2['H4 (h = 25)'] == {'supported': False, 'per_predictor': {'ewma_slope': True, 'holt': False, 'lgbm': True}}
assert {k for k in v if v[k] != v2[k]} == {'H4 (h = 25)'}
# H1 at h = 25 needs both fifo onset versions: failing with the shifted onsets alone is enough.
broken = [dict(r, supported=False) if r['hypothesis'] == 'H1 predictors' and r['predictor'] == 'lgbm'
          and r['fifo_onsets'] == 'shifted' and r['bound'] == 'lo' and r['what'].startswith('lag_f1') else r
          for r in comps]
v2 = E.verdicts(broken, share)
assert not v2['H1 predictors (h = 25)']['supported'] and v2['H1 predictors (h = 25)']['per_predictor'] == {
    'ewma_slope': True, 'holt': True, 'lgbm': False}
assert v2['H1 ceiling (h = 10)']['supported'] and v2['H1 PQ in-time share >= 50% (h = 10)']['supported']
# H2 in one (transport, h) does not touch the others.
broken = [dict(r, supported=False) if r['hypothesis'] == 'H2' and r['transport'] == 'fifo' else r for r in comps]
v2 = E.verdicts(broken, share)
assert not v2['H2 (fifo, h = 25)']['supported'] and v2['H2 (prio, h = 25)']['supported']
# PQ's in-time share under 50% at h = 10, for one predictor at one bound: its own verdict, nothing else.
low = {'10': dict(share['10'], holt={'lo': 0.45, 'hi': 0.6}), '25': share['25']}
v2 = E.verdicts(comps, low)
assert v2['H1 PQ in-time share >= 50% (h = 10)'] == {
    'supported': False, 'per_predictor': {'ewma_slope': True, 'holt': False, 'lgbm': True}}
assert v2['H1 predictors (h = 25)']['supported'] and v2['H1 ceiling (h = 10)']['supported']

# Pooled tables keep both onset versions of FQ and the leads for the distributions.
pl = E.pooled(cn, ceil)
assert set(pl['FQ']['lgbm']['25']) == {'own', 'shifted'} and set(pl['PQ']['holt']['10']) == {'own'}
assert len(pl['PA']['lgbm']['25']['own']['lo']['lead_after_lag_all_ms']) == 28 * 10
ct = E.ceiling_table(ceil)
assert ct['fifo']['10']['lo'] == {'warnable': 0, 'bursts': 300, 'share': 0.0}
assert ct['fifo, onsets shifted']['10']['hi']['warnable'] == 10 and ct['prio']['5']['lo']['bursts'] == 300

# ---- stalls: fifo - prio per seed -------------------------------------------
rows = [{'seed': s, 'mode': m, 'stall_ms': (40.0 + s % 3 if m == 'fifo' else 5.0)} for s in seeds for m in ('fifo', 'prio')]
sc = E.stall_comparison(rows)
assert sc['clearly_more_in'] == 'fifo' and sc['n'] == 10 and sc['ci'][0] > 30
rows = [{'seed': s, 'mode': m, 'stall_ms': float((s * (3 if m == 'fifo' else 7)) % 11)} for s in seeds for m in ('fifo', 'prio')]
assert E.stall_comparison(rows)['clearly_more_in'] is None
print('ok')
