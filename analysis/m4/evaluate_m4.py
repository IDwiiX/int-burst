#!/usr/bin/env python3
# Milestone 4, Phase 5: the single evaluation on the test seeds.
#   .venv/bin/python analysis/m4/evaluate_m4.py              # once; writes data/m4-test.json
#   .venv/bin/python analysis/m4/evaluate_m4.py --rehearsal  # the same code on training seeds only
# Reads analysis/m4/frozen.json, which must be committed and unmodified. Nothing
# is chosen here: the baselines use the frozen thresholds, LightGBM is retrained
# on all training seeds with the frozen settings and alarms at the frozen score
# threshold. The script refuses to run when data/m4-test.json exists; --force is
# for reproducing the result from a clean checkout, not for trying again.
# --rehearsal opens no test seed: it holds out the first two cross-validation
# folds of the training seeds, fits on the rest and writes build/m4/rehearsal.json.
# Its numbers are not results (the thresholds were chosen with those seeds).
#
# What is reported (SPEC.md: hypotheses, the notes 'what "holds" means' and
# "amendment after the cross-validation"):
#   tables      pooled metrics per cell, predictor and h at both clock-offset
#               bounds; the fifo cells at h = 5 and 10 are n/a and show the ceiling
#   ceiling     bursts for which some probe sent in the h-window was in hand
#               before the onset, per transport; fifo with its own onsets and
#               with the onsets moved by the seed's shift
#   comparisons per-seed paired differences with a percentile bootstrap 95%
#               interval (10,000 resamples of the seeds, generator seeded 0); a
#               comparison is supported if the interval excludes 0 on the
#               hypothesised side and at least 5 seeds are in it
#     H1 ceiling      prio - fifo ceiling share at h = 5, 10, 25; verdict at h = 10
#     H1 PQ share     PQ's pooled in-time share >= 50% at h = 10, per predictor
#     H1 predictors   h = 25: in-time share and lag-adjusted F1, PQ - FQ, per
#                     predictor, fifo onsets own and shifted
#     H2, H3          prio at h = 10; prio and fifo at h = 25. H3's better
#                     baseline per cell and h is the frozen one (training CV)
#     H4              h = 25
#   stalls      stalls.py on the evaluated seeds; fifo - prio per seed
# Every verdict needs all its comparisons at both offset bounds (H1: and with
# both fifo onset versions). H1 predictors, H2 and H4 are shown per predictor
# and supported only if they hold for all three.
import argparse
import json
import os
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, '..', 'ml'))
import cells as C  # noqa: E402
import crossval as CV  # noqa: E402
import stalls as S  # noqa: E402

OUT = 'data/m4-test.json'
REHEARSAL_OUT = 'build/m4/rehearsal.json'
N_BOOT, BOOT_SEED, MIN_SEEDS = 10000, 0, 5
WITHIN = (('prio', 10), ('prio', 25), ('fifo', 25))     # (transport, h) for H2 and H3
CELL_OF = {('fifo', 'queue'): 'FQ', ('fifo', 'arrival'): 'FA', ('prio', 'queue'): 'PQ', ('prio', 'arrival'): 'PA'}
BASELINES = ('ewma_slope', 'holt')


def log(msg):
    print('[%s] %s' % (time.strftime('%H:%M:%S'), msg), file=sys.stderr, flush=True)


# ---- per seed ---------------------------------------------------------------

def seed_metrics(c):
    """Metrics of one seed from its score() counts. None where the metric does
    not exist for the seed: no burst; precision without an alarm; in-time share
    or lead without a predicted burst. F1 is 0 when the seed has bursts and
    precision or recall is 0 or has no alarm to be computed from."""
    alarms, bursts, predicted = c['alarms'], c['bursts'], c['predicted']
    p = c['alarms_in_time'][0] / alarms if alarms else None
    r = c['bursts_in_time'][0] / bursts if bursts else None
    f1 = None if not bursts else (0.0 if not p or not r else 2 * p * r / (p + r))
    return {'lag_f1': f1, 'lag_precision': p, 'lag_recall': r,
            'in_time_share': c['bursts_in_time'][0] / predicted if predicted else None,
            'lead_after_lag_ms': float(np.median(c['lead_after_lag'])) if predicted else None,
            'alarms': alarms, 'bursts': bursts, 'predicted': predicted}


def minus(a, b):
    """Per-seed difference of two {seed: value}; None where either is missing."""
    return {s: (None if a[s] is None or b[s] is None else a[s] - b[s]) for s in a}


def paired_ci(diff, side, n_boot=N_BOOT, seed=BOOT_SEED):
    """diff: {seed: paired difference or None}. Mean over the seeds that have
    one, with a percentile bootstrap 95% interval over those seeds. side '>' or
    '<': where the hypothesis puts the difference. Supported only if the
    interval excludes 0 on that side and at least MIN_SEEDS seeds are used."""
    d = np.array([v for v in diff.values() if v is not None], dtype=float)
    n = len(d)
    if n == 0:
        return {'n': 0, 'mean': None, 'ci': None, 'side': side, 'supported': False}
    means = d[np.random.default_rng(seed).integers(0, n, size=(n_boot, n))].mean(axis=1)
    lo, hi = (float(x) for x in np.percentile(means, [2.5, 97.5]))
    return {'n': n, 'mean': float(d.mean()), 'ci': [lo, hi], 'side': side,
            'supported': bool(n >= MIN_SEEDS and (lo > 0 if side == '>' else hi < 0))}


# ---- fifo onsets moved by the seed's shift ----------------------------------

def seed_shifts(fifo_runs, prio_runs):
    """{seed: median of (prio onset - fifo onset) over the onsets matched across
    the seed's two runs, ms}. A seed with no matched onset takes the median
    shift of the other seeds."""
    med = {}
    for f, p in zip(fifo_runs, prio_runs):
        assert f['seed'] == p['seed']
        d, _ = C.onset_shift(f, p)
        med[f['seed']] = float(np.median(d)) if len(d) else None
    rest = [v for v in med.values() if v is not None]
    return {s: (v if v is not None else float(np.median(rest))) for s, v in med.items()}


def shifted(run, shift_ms):
    """The run with its deadlines moved by shift_ms. Only the onsets move: the
    burst labels (which probes were sent inside a burst) stay as they are."""
    return dict(run, onsets_ms={b: run['onsets_ms'][b] + shift_ms for b in C.BOUNDS})


# ---- alarms of the frozen predictors ----------------------------------------

def horizons_of(cell):
    return CV.ABLATION_HORIZONS if cell in CV.ABLATION else C.HORIZONS


def predictors_of(cell):
    return ('lgbm',) if cell in CV.ABLATION else CV.PREDICTORS


def baseline_alarms(run, side, pred, h, frozen, thr):
    x = run['sig'][CV.SCALAR[side]]
    if pred == 'ewma_slope':
        f, up = C.ewma_forecast(x, h, frozen['predictors']['ewma_slope']['alpha'])
    else:
        ab = frozen['predictors']['holt']['alpha_beta'][str(h)]
        f, up = C.holt_forecast(x, h, ab['alpha'], ab['beta'])
    return (f >= thr) & up


def lgbm_alarms(fit_runs, eval_runs, side, h, cfg, thr):
    """Fit on the fit runs' received probes sent outside bursts (lower bound),
    score every received probe of the evaluated runs, alarm at the threshold."""
    import models
    rows = [r['recv_s'] & ~r['in_burst_s']['lo'] for r in fit_runs]
    X = np.concatenate([C.features(r['sig'], side)[0][k] for r, k in zip(fit_runs, rows)])
    y = np.concatenate([C.target(r, h, 'lo')[k] for r, k in zip(fit_runs, rows)])
    booster = models.lgbm_fit(X, y, cfg)
    out = []
    for r in eval_runs:
        s = np.full(r['n'], -np.inf)
        s[r['recv_s']] = models.lgbm_predict(booster, C.features(r['sig'], side)[0][r['recv_s']])
        out.append(s >= thr)
    return out


def score_all(runs, frozen, shifts):
    """counts[(cell, pred, h, onsets, bound)] = {seed: score() counts}, for
    every cell and h that keeps its predictors. onsets is 'own', and for FQ
    also 'shifted' (the fifo queue-side cell scored against moved deadlines).
    runs[mode] = {'fit': [...], 'eval': [...]}."""
    counts = {}
    for cell, (mode, side) in {**CV.CELLS, **CV.ABLATION}.items():
        ev = runs[mode]['eval']
        for h in horizons_of(cell):
            if CV.not_applicable(mode, h):
                continue
            for pred in predictors_of(cell):
                thr = frozen['predictors'][pred]['threshold'][cell][str(h)]
                assert thr is not None, (cell, pred, h)
                if pred == 'lgbm':
                    alarms = lgbm_alarms(runs[mode]['fit'], ev, side, h,
                                         frozen['predictors']['lgbm']['per_h'][str(h)], thr)
                else:
                    alarms = [baseline_alarms(r, side, pred, h, frozen, thr) for r in ev]
                versions = [('own', ev)]
                if cell == 'FQ':
                    versions.append(('shifted', [shifted(r, shifts[r['seed']]) for r in ev]))
                for name, rs in versions:
                    for b in C.BOUNDS:
                        counts[cell, pred, h, name, b] = {r['seed']: C.score(r, al, h, b)
                                                          for r, al in zip(rs, alarms)}
            log('%s h=%d scored' % (cell, h))
    return counts


def ceilings(runs, shifts):
    """ceil[(transport, onsets, h, bound)] = {seed: (bursts some probe could
    have warned of in time, bursts)}."""
    out = {}
    versions = [('fifo', 'own', runs['fifo']['eval']),
                ('fifo', 'shifted', [shifted(r, shifts[r['seed']]) for r in runs['fifo']['eval']]),
                ('prio', 'own', runs['prio']['eval'])]
    for mode, name, rs in versions:
        for h in C.HORIZONS:
            for b in C.BOUNDS:
                out[mode, name, h, b] = {r['seed']: C.warnable(r, h, b) for r in rs}
    return out


# ---- comparisons and verdicts -----------------------------------------------

def metric(counts, cell, pred, h, name, b, key):
    return {s: seed_metrics(c)[key] for s, c in counts[cell, pred, h, name, b].items()}


def comparisons(counts, ceil, better):
    """Every comparison of H1..H4 as a record with its bootstrap interval.
    better[cell][str(h)]: the frozen better baseline of a cell (for H3)."""
    out = []

    def add(hyp, what, diff, side, **tags):
        out.append(dict(tags, hypothesis=hyp, what=what, per_seed={str(s): v for s, v in diff.items()},
                        **paired_ci(diff, side)))

    share = lambda d: {s: (n / tot if tot else None) for s, (n, tot) in d.items()}
    for h in C.HORIZONS:
        for name in ('own', 'shifted'):
            for b in C.BOUNDS:
                add('H1 ceiling', 'ceiling share, prio - fifo',
                    minus(share(ceil['prio', 'own', h, b]), share(ceil['fifo', name, h, b])), '>',
                    h=h, bound=b, fifo_onsets=name)
    h = CV.ACROSS_H
    for pred in CV.PREDICTORS:
        for key in ('in_time_share', 'lag_f1'):
            for name in ('own', 'shifted'):
                for b in C.BOUNDS:
                    add('H1 predictors', '%s, PQ - FQ' % key,
                        minus(metric(counts, 'PQ', pred, h, 'own', b, key),
                              metric(counts, 'FQ', pred, h, name, b, key)), '>',
                        h=h, bound=b, fifo_onsets=name, predictor=pred)
    for mode, h in WITHIN:
        q, a = CELL_OF[mode, 'queue'], CELL_OF[mode, 'arrival']
        best = {c: better[c][str(h)] for c in (q, a)}
        assert all(v in BASELINES for v in best.values()), best
        for b in C.BOUNDS:
            for pred in CV.PREDICTORS:
                for key, side in (('lead_after_lag_ms', '>'), ('lag_precision', '<')):
                    add('H2', '%s, arrival-side - queue-side' % key,
                        minus(metric(counts, a, pred, h, 'own', b, key),
                              metric(counts, q, pred, h, 'own', b, key)), side,
                        h=h, bound=b, transport=mode, predictor=pred)
            adv = {c: minus(metric(counts, c, 'lgbm', h, 'own', b, 'lag_f1'),
                            metric(counts, c, best[c], h, 'own', b, 'lag_f1')) for c in (q, a)}
            add('H3', 'lag_f1 of LightGBM - better baseline, arrival-side - queue-side',
                minus(adv[a], adv[q]), '>', h=h, bound=b, transport=mode,
                better_baseline={'queue': best[q], 'arrival': best[a]})
    h = CV.ACROSS_H
    for pred in CV.PREDICTORS:
        for b in C.BOUNDS:
            f1 = {c: metric(counts, c, pred, h, 'own', b, 'lag_f1') for c in CV.CELLS}
            add('H4', 'lag_f1, (PA - PQ) - (FA - FQ)',
                minus(minus(f1['PA'], f1['PQ']), minus(f1['FA'], f1['FQ'])), '>',
                h=h, bound=b, predictor=pred)
    return out


def pq_in_time(counts):
    """Pooled in-time share of PQ per predictor, h and bound (H1: >= 50% at h = 10)."""
    return {str(h): {pred: {b: C.report(list(counts['PQ', pred, h, 'own', b].values()))['in_time_share']
                            for b in C.BOUNDS} for pred in CV.PREDICTORS}
            for h in (CV.PRIMARY_H, CV.ACROSS_H)}


def verdicts(comps, pq_share):
    """{verdict: {'supported': bool, 'per_predictor': {...} where it applies}}.
    A group of comparisons is supported only if every one of them is (both
    bounds; for H1 also both fifo onset versions). H1 predictors, H2 and H4
    hold only if they hold for all three predictors."""
    ok = lambda rows: bool(rows) and all(r['supported'] for r in rows)
    sel = lambda hyp, **tags: [r for r in comps if r['hypothesis'] == hyp
                               and all(r.get(k) == v for k, v in tags.items())]
    per = lambda hyp, **tags: {p: ok(sel(hyp, predictor=p, **tags)) for p in CV.PREDICTORS}
    group = lambda by: {'supported': all(by.values()), 'per_predictor': by}
    share = pq_share[str(CV.PRIMARY_H)]
    out = {'H1 ceiling (h = %d)' % CV.PRIMARY_H: {'supported': ok(sel('H1 ceiling', h=CV.PRIMARY_H))},
           'H1 PQ in-time share >= 50%% (h = %d)' % CV.PRIMARY_H: group(
               {p: all(v is not None and v >= 0.5 for v in share[p].values()) for p in CV.PREDICTORS}),
           'H1 predictors (h = %d)' % CV.ACROSS_H: group(per('H1 predictors'))}
    for mode, h in WITHIN:
        out['H2 (%s, h = %d)' % (mode, h)] = group(per('H2', transport=mode, h=h))
    for mode, h in WITHIN:
        out['H3 (%s, h = %d)' % (mode, h)] = {'supported': ok(sel('H3', transport=mode, h=h))}
    out['H4 (h = %d)' % CV.ACROSS_H] = group(per('H4'))
    return out


def stall_comparison(rows):
    """Per-seed stall time fifo - prio with its interval; 'clearly more' in one
    transport if the interval excludes 0."""
    by = {(r['seed'], r['mode']): r['stall_ms'] for r in rows}
    diff = {s: by[s, 'fifo'] - by[s, 'prio'] for s in sorted({r['seed'] for r in rows})}
    ci = paired_ci(diff, '>')
    more = None
    if ci['ci'] and ci['n'] >= MIN_SEEDS:
        more = 'fifo' if ci['ci'][0] > 0 else ('prio' if ci['ci'][1] < 0 else None)
    return dict(ci, what='stall ms, fifo - prio', clearly_more_in=more,
                per_seed={str(s): v for s, v in diff.items()})


# ---- output -----------------------------------------------------------------

def pooled(counts, ceil):
    """Pooled reports per cell, predictor, h, onsets and bound, as nested dicts."""
    out = {}
    for (cell, pred, h, name, b), by in counts.items():
        cs = list(by.values())
        r = C.report(cs)
        r['lead_after_lag_all_ms'] = [round(x, 3) for c in cs for x in c['lead_after_lag']]
        out.setdefault(cell, {}).setdefault(pred, {}).setdefault(str(h), {}).setdefault(name, {})[b] = r
    return out


def ceiling_table(ceil):
    out = {}
    for (mode, name, h, b), by in ceil.items():
        key = mode if name == 'own' else '%s, onsets shifted' % mode
        n, tot = (sum(x) for x in zip(*by.values()))
        out.setdefault(key, {}).setdefault(str(h), {})[b] = {'warnable': n, 'bursts': tot,
                                                             'share': n / tot if tot else None}
    return out


def print_report(res):
    f = lambda v, p='%.3f': '-' if v is None else p % v
    print(res['banner'])
    print('%d seeds evaluated: %s' % (len(res['seeds']), ' '.join(map(str, res['seeds']))))
    print('\nCeiling: bursts for which some probe sent in the window was in hand before the onset')
    print('%-22s %s' % ('', '   '.join('h=%-2d lower / upper bound' % h for h in C.HORIZONS)))
    for key, by in res['ceiling'].items():
        print('%-22s %s' % (key, '   '.join('%4d / %4d of %4d     ' % (
            by[str(h)]['lo']['warnable'], by[str(h)]['hi']['warnable'], by[str(h)]['lo']['bursts'])
            for h in C.HORIZONS)))
    head = '%-7s %-10s %6s %6s %6s %6s %7s %7s %7s %6s' % (
        'cell', 'predictor', 'thr', 'lag-P', 'lag-R', 'lag-F1', 'in-time', 'lead', 'al/min', 'ep/min')
    for h in C.HORIZONS:
        for b, what in (('lo', 'lower'), ('hi', 'upper')):
            print('\nh = %d samples (%d ms), %s clock-offset bound' % (h, 2 * h, what))
            print(head)
            for cell, (mode, _) in {**CV.CELLS, **CV.ABLATION}.items():
                if h not in horizons_of(cell):
                    continue
                for pred in predictors_of(cell):
                    if CV.not_applicable(mode, h):
                        c = res['ceiling'][mode][str(h)][b]
                        print('%-7s %-10s %s; ceiling %d of %d bursts' % (
                            cell, CV.LABEL[pred], CV.NA, c['warnable'], c['bursts']))
                        continue
                    thr = res['thresholds'][pred][cell][str(h)]
                    for name, r in res['pooled'][cell][pred][str(h)].items():
                        print('%-7s %-10s %6s %6s %6s %6s %7s %7s %7.1f %6.1f%s' % (
                            cell, CV.LABEL[pred], '%.4f' % thr if pred == 'lgbm' else '%d' % thr,
                            f(r[b]['lag_precision']), f(r[b]['lag_recall']), f(r[b]['lag_f1']),
                            f(r[b]['in_time_share']), f(r[b]['lead_after_lag_ms'].get('median'), '%.1f'),
                            r[b]['alarms_per_min'], r[b]['episodes_per_min'],
                            '' if name == 'own' else '  (onsets shifted)'))
    print('\nComparisons: mean per-seed paired difference [bootstrap 95% interval], seeds used, supported')
    for r in res['comparisons']:
        tags = ', '.join('%s %s' % (k.replace('_', ' '), r[k]) for k in
                         ('h', 'bound', 'transport', 'predictor', 'fifo_onsets') if k in r)
        ci = '[%+.3f, %+.3f]' % tuple(r['ci']) if r['ci'] else '[no seed]'
        print('  %-13s %-45s %-44s %s %s n=%d %s' % (
            r['hypothesis'], r['what'][:45], tags, '%+.3f' % r['mean'] if r['mean'] is not None else '   -  ',
            ci, r['n'], 'yes' if r['supported'] else 'no'))
    print('\nPooled in-time share of PQ (H1 asks >= 0.5 at h = %d):' % CV.PRIMARY_H)
    for h, by in res['pq_in_time_share'].items():
        print('  h=%s  %s' % (h, '   '.join('%s %s / %s' % (CV.LABEL[p], f(v['lo']), f(v['hi'])) for p, v in by.items())))
    print('\nVerdicts (supported only if every comparison is, at both bounds; per predictor where it applies):')
    yn = lambda x: 'supported' if x else 'not supported'
    for k, v in res['verdicts'].items():
        by = v.get('per_predictor')
        print('  %-38s %-14s %s' % (k, yn(v['supported']), '' if by is None else '(%s)' % ', '.join(
            '%s: %s' % (CV.LABEL[p], 'yes' if x else 'no') for p, x in by.items())))
    s = res['stalls']
    print('\nStall time per transport (stalls.py):')
    for m, v in s['by_mode'].items():
        print('  %s: %.0f ms in %d runs = %.3f%% of the recorded time, %d stalls' % (
            m, v['stall_ms'], v['runs'], 100 * v['share'], v['stalls']))
    c = s['fifo_minus_prio']
    print('  per seed, fifo - prio: %+.1f ms %s; %s' % (
        c['mean'], '[%+.1f, %+.1f]' % tuple(c['ci']) if c['ci'] else '',
        'clearly more stall time in %s: read H1 with that in mind' % c['clearly_more_in']
        if c['clearly_more_in'] else 'no clear difference between the transports'))
    print('\nOnset shift per seed (median prio - fifo over matched onsets, ms): %s' % ' '.join(
        '%s:%+.1f' % kv for kv in res['onset_shift_ms'].items()))


def git(*args):
    return subprocess.run(('git',) + args, capture_output=True, text=True, check=True).stdout.strip()


def check_frozen(frozen, train_seeds):
    """The frozen file describes the code that is about to run."""
    assert frozen['train_seeds'] == sorted(train_seeds), 'training seeds differ from frozen.json'
    assert frozen['labels']['Q'] == C.Q and frozen['horizons'] == list(C.HORIZONS)
    for side, names in frozen['predictors']['lgbm']['features'].items():
        assert names == C.feature_names(side), 'feature list of %s differs from frozen.json' % side
    assert frozen['predictors']['lgbm']['per_h'] == {str(h): v for h, v in CV.lgbm_settings().items()}
    assert frozen['predictors']['holt']['alpha_beta'] == {str(h): v for h, v in CV.holt_parameters().items()}
    assert frozen['predictors']['ewma_slope']['alpha'] == CV.EWMA_ALPHA
    assert frozen['horizon_roles']['across_transports'] == CV.ACROSS_H
    assert frozen['not_applicable']['horizons'] == [h for h in C.HORIZONS if CV.not_applicable('fifo', h)]
    assert frozen['scoring']['episode_gap_ms'] == C.EPISODE_GAP_MS
    assert frozen['signals']['virtual_backlog']['service_pps'] == C.SERVICE_PPS
    for mode, h in WITHIN:
        for side in C.SIDES:
            assert frozen['better_baseline'][CELL_OF[mode, side]][str(h)] in BASELINES


def evaluate(sp, frozen, fit_seeds, eval_seeds, banner):
    runs = {}
    for mode in S.MODES:
        load = lambda seeds: [C.load_run('%s%03d' % (sp['prefixes'][mode], s)) for s in seeds]
        runs[mode] = {'fit': load(fit_seeds), 'eval': load(eval_seeds)}
        log('%s: %d runs to fit on, %d to evaluate' % (mode, len(fit_seeds), len(eval_seeds)))
    shifts = seed_shifts(runs['fifo']['eval'], runs['prio']['eval'])
    counts = score_all(runs, frozen, shifts)
    ceil = ceilings(runs, shifts)
    comps = comparisons(counts, ceil, frozen['better_baseline'])
    share = pq_in_time(counts)
    stall_rows = [S.run_stalls('%s%03d' % (sp['prefixes'][m], s)) for s in eval_seeds for m in S.MODES]
    return {'banner': banner, 'seeds': list(eval_seeds), 'fit_seeds': list(fit_seeds),
            'bootstrap': {'resamples': N_BOOT, 'seed': BOOT_SEED, 'interval': 'percentile 95%',
                          'min_seeds': MIN_SEEDS},
            'thresholds': {p: frozen['predictors'][p]['threshold'] for p in CV.PREDICTORS},
            'onset_shift_ms': {str(s): v for s, v in shifts.items()},
            'ceiling': ceiling_table(ceil), 'pooled': pooled(counts, ceil),
            'per_seed': {'|'.join(map(str, k)): {str(s): seed_metrics(c) for s, c in by.items()}
                         for k, by in counts.items()},
            'ceiling_per_seed': {'|'.join(map(str, k)): {str(s): list(v) for s, v in by.items()}
                                 for k, by in ceil.items()},
            'better_baseline': {c: v for c, v in frozen['better_baseline'].items() if c != 'rule'},
            'comparisons': comps, 'pq_in_time_share': share, 'verdicts': verdicts(comps, share),
            'stalls': {'limit_ms': S.STALL_MS, 'by_mode': S.summary(stall_rows), 'runs': stall_rows,
                       'fifo_minus_prio': stall_comparison(stall_rows)}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--rehearsal', action='store_true',
                    help='training seeds only: hold out two cross-validation folds; opens no test seed')
    ap.add_argument('--force', action='store_true', help='run although %s exists' % OUT)
    a = ap.parse_args()
    with open(CV.SPLIT) as f:
        sp = json.load(f)
    with open(CV.FROZEN) as f:
        frozen = json.load(f)
    check_frozen(frozen, sp['train'])
    rel = os.path.relpath(CV.FROZEN)

    if a.rehearsal:
        held = sorted(s for fold in frozen['cv']['folds'][:2] for s in fold)
        fit = [s for s in sorted(sp['train']) if s not in held]
        assert not set(held + fit) & set(sp['test'])
        res = evaluate(sp, frozen, fit, held,
                       'REHEARSAL on training seeds only. Not a result: the thresholds were chosen with these seeds.')
        out = REHEARSAL_OUT
        os.makedirs(os.path.dirname(out), exist_ok=True)
    else:
        if os.path.exists(OUT) and not a.force:
            sys.exit('%s exists: the test seeds have been evaluated. Not running again.' % OUT)
        if not git('ls-files', rel) or git('status', '--porcelain', rel):
            sys.exit('%s must be committed and unmodified before the test evaluation' % rel)
        res = evaluate(sp, frozen, sorted(sp['train']), sorted(sp['test']),
                       'Milestone 4, test seeds, frozen at %s (%s)' % (git('log', '-1', '--format=%h', '--', rel), rel))
        res['frozen_commit'] = git('log', '-1', '--format=%H', '--', rel)
        out = OUT
    with open(out, 'w') as f:
        json.dump(res, f, indent=1)
    print_report(res)
    log('wrote %s' % out)


if __name__ == '__main__':
    main()
