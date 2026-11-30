#!/usr/bin/env python3
# Milestone 5, Step 3 (data/m5-prereg.md and its amendments of 2026-11-17 and
# 2026-11-30):
# score the fresh seeds with the frozen thresholds and models and report every
# prediction as PASS or FAIL with both of its intervals.
#   .venv/bin/python analysis/m5/score.py --campaign A    # P1-P4 -> data/m5-result.json, .txt
#   .venv/bin/python analysis/m5/score.py --seed200       # egress-counter check -> data/m5b-cal2-seed200.json, .txt
#   .venv/bin/python analysis/m5/score.py --campaign B    # P5, P5b -> data/m5b-result.json, .txt
#   .venv/bin/python analysis/m5/score.py --rehearsal     # the 27 existing seeds through the same
#                                                         # path -> build/m5/rehearsal.* (tests the
#                                                         # script, not the predictions)
# Nothing is fitted or chosen here. Thresholds come from
# data/m5-thresholds.json (FQ, FA, PQ, PA) and data/m5-thresholds-egress.json
# (FA-egress; or the file fitted on recorded training seeds if the seed-200
# check failed); the LightGBM models are read from the files named there and
# their SHA-256 is checked. The script refuses to run if a frozen file is
# modified or not committed, if a campaign is not completely recorded, or if a
# run was recorded by the wrong data-plane program.
#
# Campaign A: seeds 201-220 (reserves 221-230), data/m5-<mode>-<seed>, the
#   unchanged Milestone 4 program. Judges P1, P2, P3, P4.
# Campaign B: seeds 231-250 (reserves 251-260), data/m5b-<mode>-<seed>, the
#   changed program (arrival counter also read at egress). Judges P5 and P5b at
#   both offset bounds; the other contrasts are reported as secondary. Seed 200
#   is its calibration seed and is never scored: data/m5b-cal2-<mode>-200 (the
#   first attempt, data/m5b-<mode>-200, failed; Amendment 3).
import argparse
import json
import os
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import freeze as F  # noqa: E402
import freeze_egress as FE  # noqa: E402
from freeze import C, CV, X  # noqa: E402

sys.path.insert(0, os.path.join(HERE, '..', 'ml'))
import evaluate_m4 as E  # noqa: E402
import seed_split  # noqa: E402
import stalls as ST  # noqa: E402
from check_csv import read_kv  # noqa: E402
from deadline_check import clock_step  # noqa: E402
from truth import backlog_samples, switch_times, truth  # noqa: E402

HORIZONS = F.HORIZONS
PRIMARY = F.PREDICTORS[0]
MARGIN = 0.05
AGE_MS = 10.0
MIN_SEEDS = 5
N_KEEP = 20
LEADS = (0, 2.0, 5.0)                 # required lead in ms; 0 = strictly before the onset
CELLS_A = dict(CV.CELLS)                                               # FQ, FA, PQ, PA
CELLS_B = dict(CELLS_A, FAe=(FE.MODE, FE.SIDE))
# name, predictor, offset bound, deadline, required lead: the first is what the
# predictions are judged on, each other one changes one thing.
SETTINGS = [dict(name=n, pred=p, bound=b, view=v, lead=L) for n, p, b, v, L in (
    ('primary', PRIMARY, 'lo', 'main', 0),
    ('upper bound', PRIMARY, 'hi', 'main', 0),
    ('strict deadline', PRIMARY, 'lo', 'strict', 0),
    ('EWMA+slope', 'ewma_slope', 'lo', 'main', 0),
    ('Holt', 'holt', 'lo', 'main', 0),
    ('lead >= 2 ms', PRIMARY, 'lo', 'main', 2.0),
    ('lead >= 5 ms', PRIMARY, 'lo', 'main', 5.0))]
CONTRASTS = {'PQ-FQ': (('PQ', 1), ('FQ', -1)), 'FA-FQ': (('FA', 1), ('FQ', -1)),
             'P3': (('FQ', 1), ('FA', -1), ('PA', -1), ('PQ', 1)),          # (FQ - FA) - (PA - PQ)
             'PA-PQ': (('PA', 1), ('PQ', -1)), 'PA-FA': (('PA', 1), ('FA', -1)),
             'FAe-FQ': (('FAe', 1), ('FQ', -1)),
             'FAe-FA': (('FAe', 1), ('FA', -1))}      # Amendment 2, section 3: secondary, no verdict
# prediction -> (campaign, contrast or None for the information age, rule,
# offset bounds it is judged at). Amendment 2 (2026-11-30): P5 is
# non-inferiority and P5b is added, both judged at both bounds.
PREDICTIONS = {'P1': ('A', 'PQ-FQ', ('within', MARGIN), ('lo',)), 'P2': ('A', 'FA-FQ', ('below', 0.0), ('lo',)),
               'P3': ('A', 'P3', ('above', 0.0), ('lo',)), 'P4': ('A', None, ('above', AGE_MS), ('lo',)),
               'P5': ('B', 'FAe-FQ', ('noninferior', MARGIN), ('lo', 'hi')),
               'P5b': ('B', 'FAe-FQ', ('above', 0.0), ('lo', 'hi'))}
BOUND_SETTING = {'lo': 'primary', 'hi': 'upper bound'}
CAMPAIGNS = {
    'A': {'prefixes': {'fifo': 'data/m5-fifo-', 'prio': 'data/m5-prio-'}, 'fresh': F.FRESH, 'reserve': F.RESERVE,
          'cells': CELLS_A, 'changed': False, 'egress_from': 'interp', 'out': 'data/m5-result'},
    'B': {'prefixes': {'fifo': 'data/m5b-fifo-', 'prio': 'data/m5b-prio-'}, 'fresh': FE.FRESH, 'reserve': FE.RESERVE,
          'cells': CELLS_B, 'changed': True, 'egress_from': 'read', 'out': 'data/m5b-result'}}
# Seed 200, second attempt (Amendment 3); the first, data/m5b-<mode>-200 and
# data/m5b-seed200.*, is kept and not read.
SEED200_PREFIXES = {'fifo': 'data/m5b-cal2-fifo-', 'prio': 'data/m5b-cal2-prio-'}
SEED200_OUT = 'data/m5b-cal2-seed200'
EGRESS_SHARES = ((1, 0.95), (2, 0.99))      # |interpolated - read| <= packets for at least this share of probes
SEED200_RULE = ('fifo run: |interpolated - read| <= 1 packet for at least 95% of the received probes '
                'and <= 2 packets for at least 99%')
log = CV.log


class Incomplete(Exception):
    """The campaign is not recorded as the pre-registration requires."""


class WrongProgram(Exception):
    """A run was recorded by the other data-plane program."""


# ---- intervals and rules -----------------------------------------------------

def intervals(diff):
    """diff: {seed: paired difference or None}. Mean over the seeds that have
    one, the percentile-bootstrap 95% interval (evaluate_m4.paired_ci: 10,000
    resamples, generator seed 0) and the t-based one: mean +- t(n - 1) x SD /
    sqrt(n), SD with n - 1. 't' is None for fewer than 2 seeds."""
    from scipy import stats
    d = np.array([v for v in diff.values() if v is not None], dtype=float)
    n = len(d)
    if n == 0:
        return {'n': 0, 'mean': None, 'boot': None, 't': None}
    t = None
    if n >= 2:
        half = float(stats.t.ppf(0.975, n - 1)) * float(d.std(ddof=1)) / np.sqrt(n)
        t = [float(d.mean() - half), float(d.mean() + half)]
    return {'n': n, 'mean': float(d.mean()), 'boot': E.paired_ci(diff, '>')['ci'], 't': t}


def _one(ci, rule):
    kind, x = rule
    if kind == 'within':
        return -x <= ci[0] and ci[1] <= x
    if kind == 'noninferior':
        return ci[0] > -x
    return ci[1] < x if kind == 'below' else ci[0] > x


def holds(iv, rule):
    """Both intervals satisfy the rule: ('within', m): inside [-m, +m];
    ('noninferior', m): lower end above -m; ('below', x); ('above', x)."""
    return bool(iv['boot'] is not None and iv['t'] is not None and _one(iv['boot'], rule) and _one(iv['t'], rule))


def _outside(iv, m):
    return bool(iv['boot'] is not None and iv['t'] is not None
                and all(ci[0] > m or ci[1] < -m for ci in (iv['boot'], iv['t'])))


def _below(iv, m):
    return bool(iv['boot'] is not None and iv['t'] is not None and all(ci[1] < -m for ci in (iv['boot'], iv['t'])))


def judge(by_h, rule):
    """by_h: {horizon, or horizon and bound: intervals}. PASS only if the rule
    holds in every entry. A failed equivalence is 'outside the margin' if both
    intervals lie entirely outside it, a failed non-inferiority if both lie
    entirely below -margin; else 'not resolved'."""
    out = {}
    for h, iv in by_h.items():
        if holds(iv, rule):
            out[h] = 'holds'
        elif rule[0] == 'within':
            out[h] = 'outside the margin' if _outside(iv, rule[1]) else 'not resolved'
        elif rule[0] == 'noninferior':
            out[h] = 'outside the margin' if _below(iv, rule[1]) else 'not resolved'
        else:
            out[h] = 'does not hold'
    return {'verdict': 'PASS' if all(v == 'holds' for v in out.values()) else 'FAIL', 'by_h': out}


# ---- seeds ---------------------------------------------------------------------

def run_recorded(prefix):
    """A run is complete once its .run record has its check_csv line (gen_dataset.sh)."""
    rec = read_kv(prefix + '.run') if os.path.exists(prefix + '.run') else None
    return bool(rec and 'check_csv' in rec)


def seed_status(seed, prefixes):
    """'missing' if a run of the seed is not recorded; None if both runs can be
    used; else the reason for the exclusion: Milestone 4's rule (check_csv),
    then a lasting clock step in either run."""
    if not all(run_recorded('%s%03d' % (prefixes[m], seed)) for m in seed_split.MODES):
        return 'missing'
    why = seed_split.seed_status(seed, prefixes)
    if why:
        return why
    steps = []
    for m in seed_split.MODES:
        g = C.s1_rows('%s%03d.csv' % (prefixes[m], seed))
        at = clock_step(g['ktime_ns'].to_numpy(dtype=np.int64), switch_times(g)[0])
        if at is not None:
            steps.append('%s: clock step at received probe %d' % (m, at))
    return '; '.join(steps) or None


def select_seeds(status, fresh, reserve, n_keep=None):
    """(kept seeds, {excluded seed: reason}). Every fresh seed must be recorded;
    each excluded seed is replaced by the next reserve seed, in order, until
    n_keep (default: the number of fresh seeds) are kept or the reserve is used
    up. Raises Incomplete if a needed seed is not recorded or a reserve seed
    was recorded without being needed."""
    n_keep = len(fresh) if n_keep is None else n_keep
    missing = [s for s in fresh if status[s] == 'missing']
    if missing:
        raise Incomplete('fresh seeds not recorded: %s' % missing)
    kept = [s for s in fresh if status[s] is None]
    excluded = {s: status[s] for s in fresh if status[s] is not None}
    for s in reserve:
        if len(kept) >= n_keep:
            if status[s] != 'missing':
                raise Incomplete('reserve seed %d is recorded but no seed needed replacing' % s)
            continue
        if status[s] == 'missing':
            raise Incomplete('reserve seed %d must be recorded: %d of %d seeds kept' % (s, len(kept), n_keep))
        if status[s] is None:
            kept.append(s)
        else:
            excluded[s] = status[s]
    return kept, excluded


def program_check(g, mode, changed):
    """The unchanged program writes 0 into the spare field (arr_since); the
    changed one writes the data arrivals during the probe's stay, which in fifo
    cannot be 0 for a whole run. Raises WrongProgram."""
    has = 'arr_since' in g.columns and not g['arr_since'].isna().any()
    since = g['arr_since'].to_numpy(dtype=np.int64) if has else None
    if not changed:
        if has and since.any():
            raise WrongProgram('arr_since is not 0: recorded by the changed program')
    elif not has:
        raise WrongProgram('no arr_since column: not recorded through the changed collector')
    elif mode == 'fifo' and not since.any():
        raise WrongProgram('arr_since is 0 in the whole fifo run: recorded by the unchanged program')


# ---- per-seed pieces -------------------------------------------------------------

def f1_at(c, lead=0):
    """F1 of one seed from cells.score counts, counting only warnings with at
    least this lead (0: in hand before the onset). None without a burst; 0 with
    bursts and no precision or recall (evaluate_m4.seed_metrics)."""
    if not c['bursts']:
        return None
    p = c['alarms_in_time'][lead] / c['alarms'] if c['alarms'] else None
    r = c['bursts_in_time'][lead] / c['bursts']
    return 0.0 if not p or not r else 2 * p * r / (p + r)


def strict_onsets_us(t_us, w, onsets_us, q=C.Q):
    """Each onset moved back to the time of the last backlog reading below q
    before it (the queue reached q somewhere between the two readings). An
    onset with no such reading stays."""
    below = np.asarray(t_us)[np.asarray(w) < q]
    onsets_us = np.asarray(onsets_us)
    j = np.searchsorted(below, onsets_us, side='left') - 1
    out = onsets_us.copy()
    out[j >= 0] = below[j[j >= 0]]
    return out


def trimmed(g, n_sent):
    """The rows cells.prepare keeps: probes the sender counted."""
    return g[g['probe_seq'].to_numpy(dtype=np.int64) < n_sent].reset_index(drop=True)


def strict_view(run, g):
    """The in-hand view of a run (cells.prepare output, before on_hand_clock)
    with every onset at its strict deadline. g: the run's s1 rows."""
    g = trimmed(g, run['n'])
    tr = truth(g, run['mode'])
    t, w = backlog_samples(g, run['mode'])
    us = strict_onsets_us(t, w, tr['onsets_us'])
    assert len(us) == len(run['onsets_ms']['lo'])
    on = {b: (1000.0 * us.astype(float) + run['offset_ns'][b] - run['t0_ns']) / 1e6 for b in C.BOUNDS}
    return X.on_hand_clock(dict(run, onsets_ms=on))


def age_diff(g):
    """P4 for one fifo run, per offset bound: median over its bursts of the age
    of the arrival reading minus the median age of the queue reading (ms).
    None without a burst that has a probe in hand."""
    a = X.info_age(g)
    return {b: float(np.median(a['arrival'][b]) - np.median(a['queue'][b])) if len(a['queue'][b]) else None
            for b in C.BOUNDS}


def egress_check(g):
    """Seed 200: the egress counter interpolated from the readings at ingress
    against the one the changed program reads (arr_cnt + arr_since), over the
    received probes of one run."""
    eg, ing, _ = switch_times(g)
    read = C.egress_counter(g['arr_cnt'], ing, eg, g['arr_since'].to_numpy(dtype=np.int64))
    err = np.abs(C.egress_counter(g['arr_cnt'], ing, eg) - read)
    since = g['arr_since'].to_numpy(dtype=np.int64)
    out = {'probes': int(len(err)), 'median': float(np.median(err)), 'p99': float(np.percentile(err, 99)),
           'max': int(err.max()), 'arr_since_median': float(np.median(since)), 'arr_since_max': int(since.max())}
    for k, share in EGRESS_SHARES:
        out['within_%d' % k] = float((err <= k).mean())
    out['pass'] = bool(all(out['within_%d' % k] >= share for k, share in EGRESS_SHARES))
    return out


# ---- scoring ---------------------------------------------------------------------

def evaluate(data, cells, thr, boosters, holt):
    """data[mode]: (cells.prepare run with its seed, its s1 rows) per kept seed,
    the same seeds in the same order in both modes. thr[cell][str(h)][predictor]
    ['threshold'], boosters[cell][h]: the frozen values. Returns per setting and
    horizon the per-seed F1 of every cell and the contrasts with their
    intervals; pooled metrics; information ages."""
    seeds = [r['seed'] for r, _ in data['fifo']]
    assert seeds == [r['seed'] for r, _ in data['prio']]
    views = {m: {'main': [X.on_hand_clock(r) for r, _ in data[m]],
                 'strict': [strict_view(r, g) for r, g in data[m]]} for m in data}
    counts = {}                                   # cell, pred, h, view, bound -> counts per seed
    for cell, (mode, side) in cells.items():
        for h in HORIZONS:
            for pred in F.PREDICTORS:
                t = thr[cell][str(h)][pred]['threshold']
                alarms = [F.alarms(v, side, h, pred, t, holt, boosters[cell][h] if pred == PRIMARY else None)
                          for v in views[mode]['main']]
                for vn in ('main', 'strict'):
                    for b in C.BOUNDS:
                        counts[cell, pred, h, vn, b] = [C.score(v, al, h, b, required=LEADS)
                                                        for v, al in zip(views[mode][vn], alarms)]
    out = {'seeds': seeds, 'settings': {}, 'pooled': {}}
    for st in SETTINGS:
        by_h = {}
        for h in HORIZONS:
            f1 = {cell: {str(s): f1_at(c, st['lead']) for s, c in
                         zip(seeds, counts[cell, st['pred'], h, st['view'], st['bound']])} for cell in cells}
            con = {}
            for name, terms in CONTRASTS.items():
                if all(cell in cells for cell, _ in terms):
                    d = {s: (None if any(f1[cell][s] is None for cell, _ in terms)
                             else sum(k * f1[cell][s] for cell, k in terms)) for s in f1[terms[0][0]]}
                    con[name] = dict(intervals(d), per_seed=d)
            by_h[str(h)] = {'f1': f1, 'contrasts': con}
        out['settings'][st['name']] = by_h
    for cell in cells:
        out['pooled'][cell] = {}
        for pred in F.PREDICTORS:
            out['pooled'][cell][pred] = {}
            for h in HORIZONS:
                row = {}
                for b in C.BOUNDS:
                    r = C.report(counts[cell, pred, h, 'main', b])
                    row[b] = {'precision': r['lag_precision'], 'recall': r['lag_recall'], 'f1': r['lag_f1'],
                              'lead_ms_median': r['lead_after_lag_ms'].get('median'), 'bursts': r['bursts'],
                              'alarms_per_min': r['alarms_per_min'], 'episodes_per_min': r['episodes_per_min']}
                out['pooled'][cell][pred][str(h)] = row
    # Information age: when the newest reading in hand at an onset was taken.
    # FA-egress reads its counter at the probe's egress, as FQ reads its depth.
    ages = {cell: {b: [] for b in C.BOUNDS} for cell in ('FQ', 'FA', 'PQ', 'PA')}
    diff = {b: {} for b in C.BOUNDS}
    for mode in ('fifo', 'prio'):
        for r, g in data[mode]:
            g = trimmed(g, r['n'])
            a = X.info_age(g)
            for side in C.SIDES:
                for b in C.BOUNDS:
                    ages[E.CELL_OF[mode, side]][b] += list(a[side][b])
            if mode == 'fifo':
                d = age_diff(g)
                for b in C.BOUNDS:
                    diff[b][str(r['seed'])] = d[b]
    out['age'] = {cell: {b: X.quantiles(v) for b, v in by.items()} for cell, by in ages.items()}
    if 'FAe' in cells:
        out['age']['FAe'] = out['age']['FQ']
    out['age_diff'] = dict(intervals(diff['lo']), per_seed=diff['lo'])
    out['age_diff_upper_bound'] = dict(intervals(diff['hi']), per_seed=diff['hi'])
    return out


def predictions(res, campaign, min_seeds=MIN_SEEDS):
    """The predictions this campaign judges, on the primary setting (lower
    offset bound) and, where a prediction says so, on the upper bound too
    (entries '10 hi', '25 hi')."""
    out = {}
    for name, (camp, contrast, rule, bounds) in PREDICTIONS.items():
        if camp != campaign:
            continue
        p = {'rule': list(rule), 'contrast': contrast, 'bounds': list(bounds)}
        if contrast is None:
            p['intervals'] = {k: res['age_diff'][k] for k in ('n', 'mean', 'boot', 't')}
            verdict = {'verdict': 'PASS' if holds(res['age_diff'], rule) else 'FAIL'}
        else:
            by_h = {}
            for b in bounds:
                st = res['settings'][BOUND_SETTING[b]]
                by_h.update({h if b == 'lo' else '%s %s' % (h, b): st[h]['contrasts'][contrast] for h in st})
            p['intervals'] = {h: {k: iv[k] for k in ('n', 'mean', 'boot', 't')} for h, iv in by_h.items()}
            verdict = judge(by_h, rule)
        if len(res['seeds']) < min_seeds:
            verdict = {'verdict': 'not judged', 'why': 'fewer than %d kept seeds' % min_seeds}
        out[name] = dict(p, **verdict)
    return out


# ---- frozen files ------------------------------------------------------------------

def git(*args):
    return subprocess.run(('git',) + args, capture_output=True, text=True).stdout.strip()


def load_frozen(paths, check_git=True):
    """Thresholds and models of the given threshold files, merged by cell.
    Every file must be committed and unmodified and every model must have the
    SHA-256 its threshold file records."""
    thr, boosters, files = {}, {}, {}
    for path in paths:
        with open(path) as f:
            fz = json.load(f)
        files[path] = F.sha256(path)
        check = [path]
        for cell, by_h in fz['cells'].items():
            thr[cell], boosters[cell] = by_h, {}
            for h, entry in by_h.items():
                m = entry[PRIMARY]['model']
                if F.sha256(m) != entry[PRIMARY]['model_sha256']:
                    sys.exit('%s: not the model that %s froze' % (m, path))
                boosters[cell][int(h)] = F.load_model(m)
                files[m] = entry[PRIMARY]['model_sha256']
                check.append(m)
        if check_git:
            for p in check:
                if not git('ls-files', p) or git('status', '--porcelain', p):
                    sys.exit('%s must be committed and unmodified' % p)
    return thr, boosters, files


def egress_thresholds():
    """Which FA-egress freeze Campaign B uses: the one on interpolated signals
    if the seed-200 check passed, the one on recorded training seeds if not."""
    if not os.path.exists(SEED200_OUT + '.json'):
        sys.exit('%s.json missing: run the seed-200 check first (--seed200)' % SEED200_OUT)
    with open(SEED200_OUT + '.json') as f:
        passed = json.load(f)['fifo']['pass']
    path = FE.OUT if passed else FE.OUT_RECORDED
    if not os.path.exists(path):
        sys.exit('%s missing: the seed-200 check failed, so FA-egress must first be frozen on the recorded '
                 'training seeds (analysis/m5/freeze_egress.py --recorded)' % path)
    return path, passed


# ---- report --------------------------------------------------------------------------

def _ci(ci, fmt='%+.3f'):
    return '   -   ' if ci is None else '[%s, %s]' % (fmt % ci[0], fmt % ci[1])


def _rule(rule):
    kind, x = rule
    if kind == 'noninferior':
        return 'lower end above -%g' % x
    return 'within [-%g, +%g]' % (x, x) if kind == 'within' else 'entirely %s %g' % (kind, x)


def render(out):
    res, L = out['result'], []
    L += ['Milestone 5, campaign %s: %s' % (out['campaign'], out['note']),
          'kept seeds (%d): %s' % (len(out['kept']), ' '.join(str(s) for s in out['kept'])),
          'excluded: %s' % ('; '.join('%s (%s)' % kv for kv in out['excluded'].items()) or 'none'), '']
    L += ['Predictions (primary: LightGBM, lower offset bound; "hi": upper offset bound; both 95% intervals '
          'must satisfy the rule)',
          '%-3s %-8s %-22s %5s %3s %8s %-18s %-18s %s' % ('', 'contrast', 'rule', 'h', 'n', 'mean', 'bootstrap',
                                                          't-based', 'result')]
    for name, p in out['predictions'].items():
        if p['contrast'] is None:
            iv = p['intervals']
            L.append('%-3s %-8s %-22s %5s %3d %8s %-18s %-18s %s' % (
                name, 'age, ms', _rule(p['rule']), '-', iv['n'], '   -' if iv['mean'] is None else '%+.2f' % iv['mean'],
                _ci(iv['boot'], '%+.2f'), _ci(iv['t'], '%+.2f'), p['verdict']))
        else:
            for h, iv in p['intervals'].items():
                L.append('%-3s %-8s %-22s %5s %3d %8s %-18s %-18s %s' % (
                    name, p['contrast'], _rule(p['rule']), h, iv['n'], '   -' if iv['mean'] is None else '%+.3f' % iv['mean'],
                    _ci(iv['boot']), _ci(iv['t']), p.get('by_h', {}).get(h, '')))
            L.append('%-3s %s%s' % (name, p['verdict'], ' (%s)' % p['why'] if 'why' in p else ''))
    L += ['', 'All contrasts, per setting (mean of the per-seed differences of F1; bootstrap; t-based)']
    for st in SETTINGS:
        L.append('%s:' % st['name'])
        for h, r in res['settings'][st['name']].items():
            for name, iv in r['contrasts'].items():
                L.append('  h=%-2s %-7s n=%-2d %8s  %-18s %-18s' % (
                    h, name, iv['n'], '   -' if iv['mean'] is None else '%+.3f' % iv['mean'], _ci(iv['boot']), _ci(iv['t'])))
    L += ['', 'Per cell, pooled over the kept seeds, lower bound (upper bound F1 in brackets)',
          '%-4s %-10s %3s %6s %6s %6s %8s %9s %8s' % ('cell', 'predictor', 'h', 'prec', 'recall', 'F1', '(F1 up)',
                                                      'lead ms', 'epis/min')]
    f = lambda v, p='%6.3f': '   -  ' if v is None else p % v
    for cell, by in res['pooled'].items():
        for pred, by_h in by.items():
            for h, r in by_h.items():
                L.append('%-4s %-10s %3s %s %s %s  (%s) %9s %8.1f' % (
                    cell, CV.LABEL[pred], h, f(r['lo']['precision']), f(r['lo']['recall']), f(r['lo']['f1']),
                    f(r['hi']['f1'], '%.3f'), f(r['lo']['lead_ms_median'], '%.1f'), r['lo']['episodes_per_min']))
    L += ['', 'Information age at the onset, ms (median / p90 over bursts; lower bound, upper bound)']
    for cell, by in res['age'].items():
        L.append('%-4s %s' % (cell, '   '.join('%s %s / %s (n=%d)' % (
            b, f(q['median'], '%.1f'), f(q['p90'], '%.1f'), q['n']) for b, q in by.items())))
    iv = res['age_diff_upper_bound']
    L.append('FA - FQ per seed, upper bound: n=%d mean %s  %s %s' % (
        iv['n'], f(iv['mean'], '%+.2f'), _ci(iv['boot'], '%+.2f'), _ci(iv['t'], '%+.2f')))
    if out['stalls']:
        L += ['', 'Stalls (analysis/m4/stalls.py)']
        for mode, s in out['stalls'].items():
            L.append('%-4s %d runs, %.0f ms stalled (%.3f%% of the recorded time), %d stalls, longest %.1f ms' % (
                mode, s['runs'], s['stall_ms'], 100 * s['share'], s['stalls'], s['longest_ms']))
    return '\n'.join(L) + '\n'


# ---- main ----------------------------------------------------------------------------

def load_data(prefixes, seeds, egress_from, changed):
    data = {}
    for mode in ('fifo', 'prio'):
        data[mode] = []
        for s in seeds:
            p = '%s%03d' % (prefixes[mode], s)
            g = C.s1_rows(p + '.csv')
            if changed is not None:
                try:
                    program_check(g, mode, changed)
                except WrongProgram as e:
                    sys.exit('%s: %s. Nothing was scored.' % (p, e))
            data[mode].append((C.load_run(p, egress_from), g))
        log('%s: %d runs loaded' % (mode, len(seeds)))
    return data


def run_campaign(name, camp, kept, excluded, threshold_files, note, check_git=True):
    thr, boosters, files = load_frozen(threshold_files, check_git)
    data = load_data(camp['prefixes'], kept, camp['egress_from'], camp['changed'])
    res = evaluate(data, camp['cells'], thr, boosters, CV.holt_parameters())
    rows = [ST.run_stalls('%s%03d' % (camp['prefixes'][m], s)) for m in ('fifo', 'prio') for s in kept]
    return {'campaign': name, 'note': note, 'kept': kept, 'excluded': {str(k): v for k, v in excluded.items()},
            'frozen_files': files, 'commit': git('rev-parse', 'HEAD'), 'result': res,
            'predictions': predictions(res, name), 'stalls': ST.summary(rows)}


def differs_from_freeze(res, thr):
    """Rehearsal only: pooled F1 of EWMA+slope and Holt in every cell, horizon
    and bound against what the freeze recorded for the frozen threshold on the
    same seeds. LightGBM cannot be compared this way: the freeze scored it out
    of fold, here the model fitted on all seeds scores the seeds it was fitted
    on."""
    bad = []
    for cell, by in res['pooled'].items():
        for pred, by_h in by.items():
            if pred == PRIMARY:
                continue
            for h, row in by_h.items():
                for b in C.BOUNDS:
                    want = thr[cell][h][pred]['all_f1'][b]
                    if row[b]['f1'] is None or abs(row[b]['f1'] - want) > 1e-9:
                        bad.append('%s %s h=%s %s: %s, frozen %s' % (cell, pred, h, b, row[b]['f1'], want))
    return bad


def write(out, path):
    with open(path + '.json', 'w') as f:
        json.dump(out, f, indent=1)
    text = render(out)
    with open(path + '.txt', 'w') as f:
        f.write(text)
    print(text)
    log('wrote %s.json, .txt' % path)


def seed200():
    out = {'seed': FE.CAL, 'rule': SEED200_RULE}
    for mode in ('fifo', 'prio'):
        p = '%s%03d' % (SEED200_PREFIXES[mode], FE.CAL)
        if not run_recorded(p):
            sys.exit('%s is not recorded' % p)
        g = trimmed(C.s1_rows(p + '.csv'), int(read_kv(p + '.sent')['sent']))
        try:
            program_check(g, mode, changed=True)
        except WrongProgram as e:
            sys.exit('%s: %s' % (p, e))
        out[mode] = dict(egress_check(g), run=p, check_csv=read_kv(p + '.run').get('check_csv'))
    out['pass'] = out['fifo']['pass']
    with open(SEED200_OUT + '.json', 'w') as f:
        json.dump(out, f, indent=1)
    L = ['Seed 200: interpolated egress counter against the counter the changed program reads', out['rule']]
    for mode in ('fifo', 'prio'):
        c = out[mode]
        L.append('%-4s %d probes: within 1 packet %.4f, within 2 packets %.4f; |error| median %.1f, p99 %.1f, max %d; '
                 'arrivals during the stay: median %.0f, max %d' % (
                     mode, c['probes'], c['within_1'], c['within_2'], c['median'], c['p99'], c['max'],
                     c['arr_since_median'], c['arr_since_max']))
    L.append('check: %s' % ('PASS' if out['pass'] else 'FAIL: FA-egress must be fitted on recorded training seeds'))
    with open(SEED200_OUT + '.txt', 'w') as f:
        f.write('\n'.join(L) + '\n')
    print('\n'.join(L))


def main():
    ap = argparse.ArgumentParser()
    grp = ap.add_mutually_exclusive_group(required=True)
    grp.add_argument('--campaign', choices=sorted(CAMPAIGNS))
    grp.add_argument('--seed200', action='store_true')
    grp.add_argument('--rehearsal', action='store_true')
    a = ap.parse_args()
    if a.seed200:
        return seed200()
    if a.rehearsal:
        # The 27 existing seeds through both campaigns' path, FA-egress on its
        # interpolated counter. The thresholds were chosen on these very seeds:
        # this checks the script against the freeze, it tests no prediction.
        with open(CV.SPLIT) as f:
            sp = json.load(f)
        camp = dict(CAMPAIGNS['B'], prefixes=sp['prefixes'], egress_from='interp', changed=None)
        os.makedirs(F.CACHE, exist_ok=True)
        out = run_campaign('B', camp, F.existing_seeds(sp), {}, [F.OUT, FE.OUT],
                           'REHEARSAL on the Milestone 4 seeds the thresholds were chosen on; not a result',
                           check_git=False)
        out['predictions'] = dict(predictions(out['result'], 'A'), **out['predictions'])
        write(out, '%s/rehearsal' % F.CACHE)
        bad = differs_from_freeze(out['result'], load_frozen([F.OUT, FE.OUT], check_git=False)[0])
        if bad:
            sys.exit('pooled F1 differs from the freeze:\n  ' + '\n  '.join(bad))
        return log('EWMA+slope and Holt: pooled F1 equals the freeze in every cell, horizon and bound; '
                   'LightGBM is scored in sample here')
    camp = CAMPAIGNS[a.campaign]
    status = {s: seed_status(s, camp['prefixes']) for s in camp['fresh'] + camp['reserve']}
    try:
        kept, excluded = select_seeds(status, camp['fresh'], camp['reserve'], N_KEEP)
    except Incomplete as e:
        sys.exit('campaign %s: %s. Nothing was scored.' % (a.campaign, e))
    files, note = [F.OUT], 'unchanged Milestone 4 program; judges P1 to P4'
    if a.campaign == 'B':
        path, passed = egress_thresholds()
        files.append(path)
        note = 'changed program; judges P5; FA-egress frozen on %s' % (
            'interpolated signals (seed-200 check passed)' if passed else 'recorded training seeds (seed-200 check failed)')
    write(run_campaign(a.campaign, camp, kept, excluded, files, note), camp['out'])


if __name__ == '__main__':
    main()
