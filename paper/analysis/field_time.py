#!/usr/bin/env python3
# Paper, item 12 (paper/ANALYSIS_PLAN.md): which fields are old? Exploratory;
# changes no registered verdict.
#   .venv/bin/python paper/analysis/field_time.py     # paper/results/field_time.json
# Fields of the same FIFO probes, scored on the in-hand clock:
#   depth            W, the dequeue depth                       (departure)
#   hop latency      the probe's wait x 750 pkt/s, in packets   (arrival)
#   ingress counter  V, rate                                    (arrival)
#   egress counter   Ve, rate_e; Campaign B only                (departure)
# Predictors: EWMA+slope and Holt on each field; the fluid model on both
# counters; LightGBM refitted on depth alone and on hop latency alone (FQ's
# frozen model uses both together). Correcting for the known wait: the fluid
# model projected over h + wait, and LightGBM on the ingress counter + the wait.
# Thresholds: the freeze's rule on the 27 Milestone 4 seeds; Milestone 5 A and
# B are scored once. Everything the freeze or item 7 already has is reproduced
# first ('reproduction').
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import baselines as B  # noqa: E402
import common as K  # noqa: E402
from common import C, CV, E, F, S, X  # noqa: E402
from truth import backlog_samples, offset_bounds, switch_times, truth  # noqa: E402

PORT_PPS = 750.0                    # s1's port toward s2, probes and data
FIELDS = {'depth': 'W', 'hop latency': 'L', 'ingress counter': 'V', 'egress counter': 'Ve'}
FROZEN_CELL = {'depth': 'FQ', 'ingress counter': 'FA', 'egress counter': 'FAe'}
FLUID = {'ingress counter': ('V', 'rate'), 'egress counter': ('Ve', 'rate_e')}
TRENDS = ('ewma_slope', 'holt')
BEFORE_MS = (5, 12.8, 20, 50)
CLEAR = 0.05
WORKERS = 4                         # processes for loading and for the models without LightGBM
_JOBS = {}                          # (field, predictor, h) -> by_level arguments, read by forked workers


# ---- fields and predictors ------------------------------------------------------

def packets(wait_ms):
    """A wait in ms as packets drained at the port's rate."""
    return np.asarray(wait_ms, dtype=float) * PORT_PPS / 1000.0


def with_fields(run, egress):
    """The run with hop latency in packets as sig['L']; without an egress
    counter, its keys are removed so that nothing can score them."""
    sig = dict(run['sig'], L=packets(run['sig']['delay']))
    if not egress:
        del sig['Ve'], sig['rate_e']
    return dict(run, sig=sig)


def trend_forecasts(x, h, holt):
    """The two baselines of the freeze (crossval.baseline_forecasts) on any series."""
    return {'ewma_slope': C.ewma_forecast(x, h, CV.EWMA_ALPHA),
            'holt': C.holt_forecast(x, h, holt[h]['alpha'], holt[h]['beta'])}


def fluid_corrected(V, rate, wait_ms, h):
    """The fluid model rolled forward by the reading's extra age as well."""
    return B.fluid_forecast(V, rate, h + np.asarray(wait_ms, dtype=float) / K.PERIOD_MS)


def features(sig, kind):
    """LightGBM columns. One field: Milestone 3's columns for it and the samples
    since it was last at least Q."""
    if kind == 'depth + hop latency':
        return C.features(sig, 'queue')[0]
    if kind == 'ingress counter + wait':
        return np.column_stack([C.features(sig, 'arrival')[0], *C._block(sig['delay'], 'wait')[0]]).astype(np.float32)
    x = sig[FIELDS[kind]]
    return np.column_stack(C._block(x, kind)[0] + C._since(x, kind)[0]).astype(np.float32)


# ---- at the onsets ---------------------------------------------------------------

def at_onsets(g):
    """Per bound and onset, for the newest probe in hand: hop latency in
    packets, and the backlog on s1's clock when it entered and when it left."""
    tr = truth(g, 'fifo')
    eg, ing, _ = switch_times(g)
    t, w = backlog_samples(g, 'fifo')
    backlog = lambda x: w[np.maximum(np.searchsorted(t, x, side='right') - 1, 0)].astype(float)
    lat, kt = packets(g['qtime_us'].to_numpy(dtype=float) / 1e3), g['ktime_ns'].to_numpy(dtype=np.int64)
    out = {}
    for b, off in zip(C.BOUNDS, offset_bounds(g)):
        j = np.searchsorted(kt, 1000 * tr['onsets_us'].astype(np.int64) + off, side='left') - 1
        j = j[j >= 0]
        out[b] = {'latency': lat[j], 'at_ingress': backlog(ing[j]), 'at_egress': backlog(eg[j])}
    return out


def depth_before(tr, before_ms):
    """Backlog on the ground-truth grid this long before each onset."""
    i = np.searchsorted(tr['grid_us'], tr['onsets_us'])
    out = {}
    for ms in before_ms:
        k = i - int(round(ms * 1000 / (tr['grid_us'][1] - tr['grid_us'][0])))
        out[ms] = [float(x) for x in tr['W'][k[k >= 0]]]
    return out


# ---- scoring ----------------------------------------------------------------------

def episodes(view, alarm_s, h, bound):
    """(alarm episodes, those without a true positive), alarms chosen as in cells.score."""
    t = view['send_s'][np.asarray(alarm_s, dtype=bool) & view['recv_s'] & ~view['in_burst_s'][bound]]
    if not len(t):
        return 0, 0
    on = view['onsets_ms'][bound]
    nxt = np.searchsorted(on, t, side='right')
    hit = np.zeros(len(t), dtype=bool)
    ok = nxt < len(on)
    hit[ok] = on[nxt[ok]] - t[ok] <= h * view['period_ms']
    ep = np.concatenate(([0], np.cumsum(np.diff(t) >= C.EPISODE_GAP_MS)))
    return int(ep[-1]) + 1, int(np.sum(np.bincount(ep, weights=hit) == 0))


def scored(views, alarms, h):
    out = {}
    for b in C.BOUNDS:
        cs = [C.score(v, al, h, b) for v, al in zip(views, alarms)]
        r = C.report(cs)
        eps = np.array([episodes(v, al, h, b) for v, al in zip(views, alarms)]).sum(0)
        assert eps[0] == r['episodes']
        out[b] = {'f1': r['lag_f1'], 'precision': r['lag_precision'], 'recall': r['lag_recall'],
                  'lead_ms_median': r['lead_after_lag_ms'].get('median'), 'bursts': r['bursts'],
                  'episodes_per_hour': 60 * float(eps[0]) / r['minutes'],
                  'false_episodes_per_hour': 60 * float(eps[1]) / r['minutes'],
                  'f1_per_seed': {str(v['seed']): S.f1_at(c) for v, c in zip(views, cs)}}
    return out


def by_level(train, tests, fn, h, folds):
    """fn(view) -> (forecast, rising). Level chosen on the training views by the
    freeze's rule, then each campaign scored once."""
    fc = [fn(v) for v in train]
    t, cv_f1 = B.choose(train, lambda i, t: (fc[i][0] >= CV.LEVELS[t]) & fc[i][1], h, folds)
    row = {'threshold': CV.LEVELS[t], 'cv_f1': cv_f1}
    for camp, views in tests.items():
        row[camp] = scored(views, [(f >= CV.LEVELS[t]) & up for f, up in map(fn, views)], h)
    return row


def run_job(key):
    return by_level(*_JOBS[key])


def by_lgbm(train, tests, kind, h, folds, cfg):
    """LightGBM on one set of columns, everything else as freeze.freeze_cell."""
    import models
    Xs = [features(v['sig'], kind) for v in train]
    oof = CV.lgbm_oof(train, kind, h, cfg, folds, Xs)
    cand = CV.lgbm_candidates(train, oof)
    _, t, o, _ = CV.cross_validate(train, CV.lgbm_alarm(oof, cand), len(cand), h, folds)
    rows = [v['recv_s'] & ~v['in_burst_s']['lo'] for v in train]
    booster = models.lgbm_fit(np.concatenate([x[k] for x, k in zip(Xs, rows)]),
                              np.concatenate([C.target(v, h, 'lo')[k] for v, k in zip(train, rows)]), cfg)
    out = {'threshold': cand[t], 'cv_f1': {b: C.lag_f1(o[b]) for b in C.BOUNDS}}
    for camp, views in tests.items():
        alarms = []
        for v in views:
            s = np.full(v['n'], -np.inf)
            s[v['recv_s']] = models.lgbm_predict(booster, features(v['sig'], kind)[v['recv_s']])
            alarms.append(s >= cand[t])
        out[camp] = scored(views, alarms, h)
    return out


# ---- reading the outcome ------------------------------------------------------------

def verdict(ivs):
    """Of the intervals of hop latency - depth (ANALYSIS_PLAN.md, item 12)."""
    if any(iv['mean'] > -CLEAR for iv in ivs):
        return 'incomplete'
    return 'loses clearly' if all(max(iv['boot'][1], iv['t'][1]) < -CLEAR for iv in ivs) else 'mixed'


def closed(ingress, corrected, egress):
    """Share of the ingress-to-egress gap that a correction closes."""
    return (corrected - ingress) / (egress - ingress)


def paired(a, b):
    return {bound: {k: v for k, v in S.intervals(E.minus(a[bound], b[bound])).items() if k in ('n', 'mean', 'boot', 't')}
            for bound in C.BOUNDS}


# ---- the runs -------------------------------------------------------------------------

def load(job):
    """One FIFO run -> (view, what holds at its onsets or None)."""
    prefix, egress_from, egress, onsets = job
    r = C.load_run(prefix, egress_from)
    view = with_fields(X.on_hand_clock(r), egress)
    if not onsets:
        return view, None
    g = S.trimmed(C.s1_rows(prefix + '.csv'), r['n'])
    return view, {'age': X.info_age(g), 'fields': at_onsets(g), 'before': depth_before(truth(g, 'fifo'), BEFORE_MS)}


def onset_summary(stats):
    med = lambda xs: float(np.median(np.concatenate(xs)))
    out = {'median_backlog_before_onset': {str(ms): float(np.median([x for s in stats for x in s['before'][ms]]))
                                           for ms in BEFORE_MS}}
    for b in C.BOUNDS:
        lat, i, e = (np.concatenate([s['fields'][b][k] for s in stats]) for k in ('latency', 'at_ingress', 'at_egress'))
        out[b] = {'onsets': len(lat),
                  'age_ms_departure': med([s['age']['queue'][b] for s in stats]),
                  'age_ms_arrival': med([s['age']['arrival'][b] for s in stats]),
                  'hop_latency_packets': float(np.median(lat)), 'backlog_at_ingress': float(np.median(i)),
                  'backlog_at_egress': float(np.median(e)),
                  'abs_error_ingress': float(np.median(np.abs(lat - i))),
                  'abs_error_egress': float(np.median(np.abs(lat - e))),
                  'closer_to_ingress': float(np.mean(np.abs(lat - i) < np.abs(lat - e)))}
    return out


def main():
    p4, s4 = K.m4_all()
    folds = B.folds_for(s4)
    jobs = [(K.prefix(p4, 'fifo', s), 'interp', True, False) for s in s4]
    for camp, src in (('A', 'interp'), ('B', 'read')):
        p, seeds = K.m5(camp)
        jobs += [(K.prefix(p, 'fifo', s), src, camp == 'B', True) for s in seeds]
    with ProcessPoolExecutor(WORKERS) as ex:
        loaded = list(ex.map(load, jobs))
    train = [v for v, _ in loaded[:len(s4)]]
    n_a = len(K.m5('A')[1])
    tests = {'A': loaded[len(s4):len(s4) + n_a], 'B': loaded[len(s4) + n_a:]}
    stats = {c: [s for _, s in x] for c, x in tests.items()}
    tests = {c: [v for v, _ in x] for c, x in tests.items()}
    K.log('loaded %d + %d + %d fifo runs' % (len(train), len(tests['A']), len(tests['B'])))

    thr = dict(K.load_json(F.OUT)['cells'], **K.load_json(K.FE.OUT)['cells'])
    reg = {c: K.load_json(K.M5_RESULT[c])['result'] for c in 'AB'}
    item7 = K.load_json('paper/results/baselines.json')['baselines']
    holt, cfg = CV.holt_parameters(), CV.lgbm_settings()
    same = lambda a, b: abs(a - b) < 1e-12
    out = dict(K.provenance('paper/analysis/field_time.py', [
        'data/m4-split.json', 'data/m4-fifo-1xx.csv', 'data/m5-fifo-2xx.csv', 'data/m5b-fifo-2xx.csv',
        'data/m5-thresholds.json', 'data/m5-thresholds-egress.json', 'data/m5-result.json', 'data/m5b-result.json',
        'paper/results/baselines.json']),
        port_pps=PORT_PPS, scores={}, frozen_lgbm={}, contrasts={}, reproduction={},
        onsets={c: onset_summary(s) for c, s in stats.items()})
    for c in 'AB':
        for b in C.BOUNDS:
            o, a = out['onsets'][c][b], reg[c]['age']
            out['reproduction']['age %s %s' % (c, b)] = same(o['age_ms_departure'], a['FQ'][b]['median']) and \
                same(o['age_ms_arrival'], a['FA'][b]['median'])
    K.log('onsets: %s' % {c: out['onsets'][c]['lo'] for c in 'AB'})

    having = lambda key: {c: v for c, v in tests.items() if key in v[0]['sig']}
    for h in K.HORIZONS:
        for field, key in FIELDS.items():
            for p in TRENDS:
                fn = lambda v, key=key, h=h, p=p: trend_forecasts(v['sig'][key], h, holt)[p]
                _JOBS[field, p, h] = (train, having(key), fn, h, folds)
        for field, (vk, rk) in FLUID.items():
            fn = lambda v, vk=vk, rk=rk, h=h: B.fluid_forecast(v['sig'][vk], v['sig'][rk], h)
            _JOBS[field, 'fluid', h] = (train, having(vk), fn, h, folds)
        fn = lambda v, h=h: fluid_corrected(v['sig']['V'], v['sig']['rate'], v['sig']['delay'], h)
        _JOBS['ingress counter + wait', 'fluid', h] = (train, tests, fn, h, folds)
    with ProcessPoolExecutor(WORKERS, mp_context=get_context('fork')) as ex:
        rows = dict(zip(_JOBS, ex.map(run_job, list(_JOBS))))     # thresholds, and scores per campaign
    for (field, p, h), r in rows.items():
        if p == 'fluid' and field in FLUID:
            w = item7['fluid, %s, h=%d' % (field, h)]
            out['reproduction']['%s fluid h=%d' % (field, h)] = r['threshold'] == w['level'] and all(
                same(r['B'][b]['f1'], w['m5'][b]['f1']) for b in C.BOUNDS)
        elif p in TRENDS and field in FROZEN_CELL:
            cell = FROZEN_CELL[field]
            out['reproduction']['%s %s h=%d' % (field, p, h)] = \
                r['threshold'] == thr[cell][str(h)][p]['threshold'] and all(
                    same(r[c][b]['f1'], reg[c]['pooled'][cell][p][str(h)][b]['f1'])
                    for c in 'AB' if c in r for b in C.BOUNDS)
    K.log('trend and fluid models done; reproduced: %s' % all(out['reproduction'].values()))
    assert all(out['reproduction'].values()), out['reproduction']

    # The refit code must give FQ's frozen threshold and registered score from FQ's columns.
    r = by_lgbm(train, tests, 'depth + hop latency', 25, folds, cfg[25])
    out['reproduction']['LightGBM refit of FQ h=25'] = same(r['threshold'], thr['FQ']['25']['lgbm']['threshold']) and all(
        same(r[c][b]['f1'], reg[c]['pooled']['FQ']['lgbm']['25'][b]['f1']) for c in 'AB' for b in C.BOUNDS)
    K.log('FQ refit at h=25 reproduces the freeze: %s' % out['reproduction']['LightGBM refit of FQ h=25'])
    for h in K.HORIZONS:
        for kind in ('depth', 'hop latency', 'ingress counter + wait'):
            r = rows[kind, 'lgbm', h] = by_lgbm(train, tests, kind, h, folds, cfg[h])
            K.log('LightGBM, %s, h=%d: F1 A %.3f, B %.3f' % (kind, h, r['A']['lo']['f1'], r['B']['lo']['f1']))
    out['reproduction_exact'] = all(out['reproduction'].values())

    for (field, p, h), r in rows.items():
        out['scores']['%s, %s, h=%d' % (field, p, h)] = r
    per_seed = lambda field, p, h, c: {b: rows[field, p, h][c][b]['f1_per_seed'] for b in C.BOUNDS}
    frozen = lambda cell, h, c: {b: reg[c]['settings'][S.BOUND_SETTING[b]][str(h)]['f1'][cell] for b in C.BOUNDS}
    for c in 'AB':
        out['frozen_lgbm'][c] = {cell: {str(h): {b: reg[c]['pooled'][cell]['lgbm'][str(h)][b]['f1'] for b in C.BOUNDS}
                                        for h in K.HORIZONS} for cell in ('FQ', 'FA', 'FAe') if cell in reg[c]['pooled']}
    con = out['contrasts']
    for h in K.HORIZONS:
        for c in 'AB':
            for p in TRENDS + ('lgbm',):
                get = lambda field: frozen(FROZEN_CELL[field], h, c) if p == 'lgbm' and field.endswith('counter') \
                    else per_seed(field, p, h, c)
                for other in ('depth', 'ingress counter') + (('egress counter',) if c == 'B' else ()):
                    con['hop latency - %s, %s, %s, h=%d' % (other, p, c, h)] = paired(get('hop latency'), get(other))
            for p in ('fluid', 'lgbm'):
                raw = {f: frozen(FROZEN_CELL[f], h, c) if p == 'lgbm' else per_seed(f, p, h, c)
                       for f in ('ingress counter',) + (('egress counter',) if c == 'B' else ())}
                fix = per_seed('ingress counter + wait', p, h, c)
                con['corrected - ingress counter, %s, %s, h=%d' % (p, c, h)] = paired(fix, raw['ingress counter'])
                if c == 'B':
                    con['egress counter - corrected, %s, B, h=%d' % (p, h)] = paired(raw['egress counter'], fix)
                    mean = lambda x: float(np.mean([v for v in x['lo'].values() if v is not None]))
                    out.setdefault('share_of_gap_closed', {})['%s, h=%d' % (p, h)] = closed(
                        mean(raw['ingress counter']), mean(fix), mean(raw['egress counter']))
    out['verdict'] = {'hop latency': verdict([v['lo'] for k, v in con.items() if k.startswith('hop latency - depth')]),
                      'software undoes the age': {p: all(out['share_of_gap_closed']['%s, h=%d' % (p, h)] > 0.5
                                                         for h in K.HORIZONS) for p in ('fluid', 'lgbm')}}
    K.log('verdict: %s' % out['verdict'])
    K.write_result('field_time', out)


if __name__ == '__main__':
    main()
