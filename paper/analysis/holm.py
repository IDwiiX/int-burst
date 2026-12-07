#!/usr/bin/env python3
# Paper, Phase 1, item 4 (paper/ANALYSIS_PLAN.md): Holm correction across
# Milestone 5's registered predictions. Exploratory; changes no registered verdict.
#   .venv/bin/python paper/analysis/holm.py      # paper/results/holm.json
# Family: P1, P2, P3, P4, P5, P5b (all six registered predictions). A
# prediction passes only if every entry holds (horizons; P5, P5b also bounds),
# so it is an intersection-union test: its p-value is the largest of its
# entries'. Entry p-values, one-sided against the rule's boundary:
#   above x / below x / non-inferiority (above -m): one test
#   equivalence within [-m, +m] (P1): TOST, the larger of the two one-sided tests
# Two kinds, as there are two registered intervals:
#   t-based    Student's t on the per-seed differences
#   bootstrap  (resampled means on the wrong side + 1) / (B + 1), with the
#              registered resamples (10,000, generator seed 0, evaluate_m4.paired_ci)
# Holm's step-down at one-sided alpha = 0.025 (the level of the registered
# two-sided 95% intervals); 0.05 for reference. A prediction survives if it is
# rejected under both kinds of p-value. Variant: the family without P5b.
# Bonferroni (alpha / family size) is reported for reference.
import os
import sys

import numpy as np
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as K  # noqa: E402

FAMILY = ('P1', 'P2', 'P3', 'P4', 'P5', 'P5b')
ALPHAS = (0.025, 0.05)


def _values(diff):
    return np.array([v for v in diff.values() if v is not None], dtype=float)


def p_t(diff, kind, x):
    """One-sided t p-value of the per-seed differences for the rule (kind, x).
    'above' x, 'below' x, 'noninferior' m (above -m), 'within' m (TOST)."""
    if kind == 'within':
        a, b = p_t(diff, 'above', -x), p_t(diff, 'below', x)
        return None if a is None else max(a, b)
    if kind == 'noninferior':
        return p_t(diff, 'above', -x)
    d = _values(diff)
    if len(d) < 2:
        return None
    t = (d.mean() - x) / (d.std(ddof=1) / np.sqrt(len(d)))
    return float(stats.t.sf(t, len(d) - 1) if kind == 'above' else stats.t.cdf(t, len(d) - 1))


def boot_means(diff, n_boot=K.E.N_BOOT, seed=K.E.BOOT_SEED):
    """The registered resampled means (evaluate_m4.paired_ci draws them so)."""
    d = _values(diff)
    return d[np.random.default_rng(seed).integers(0, len(d), size=(n_boot, len(d)))].mean(axis=1)


def p_boot(diff, kind, x):
    if kind == 'within':
        return max(p_boot(diff, 'above', -x), p_boot(diff, 'below', x))
    if kind == 'noninferior':
        return p_boot(diff, 'above', -x)
    m = boot_means(diff)
    wrong = (m <= x) if kind == 'above' else (m >= x)
    return float((wrong.sum() + 1) / (len(m) + 1))


def iut(ps):
    """Intersection-union: the largest entry p-value (None if any is missing)."""
    return None if any(p is None for p in ps) else max(ps)


def holm(ps, alpha):
    """Holm's step-down over {name: p}. A missing p is never rejected.
    Returns rejected flags, adjusted p-values and the order."""
    names = sorted((k for k in ps if ps[k] is not None), key=lambda k: ps[k])
    m = len(ps)
    rejected = {k: False for k in ps}
    adjusted = {k: None for k in ps}
    run, go = 0.0, True
    for i, k in enumerate(names):
        run = max(run, min(1.0, (m - i) * ps[k]))
        adjusted[k] = run
        if go and ps[k] <= alpha / (m - i):
            rejected[k] = True
        else:
            go = False
    return {'rejected': rejected, 'adjusted': adjusted, 'order': names,
            'thresholds': {k: alpha / (m - i) for i, k in enumerate(names)}}


def entry_diffs(res, campaign):
    """{prediction: {entry: per-seed differences}} and rules, from the
    registered result files."""
    out = {}
    for name, (camp, contrast, rule, bounds) in K.S.PREDICTIONS.items():
        if camp != campaign:
            continue
        if contrast is None:
            out[name] = (rule, {'-': res['result']['age_diff']['per_seed']})
            continue
        ent = {}
        for b in bounds:
            st = res['result']['settings'][K.S.BOUND_SETTING[b]]
            for h in ('10', '25'):
                ent[h if b == 'lo' else '%s %s' % (h, b)] = st[h]['contrasts'][contrast]['per_seed']
        out[name] = (rule, ent)
    return out


def main():
    res = {c: K.load_json(K.M5_RESULT[c]) for c in 'AB'}
    diffs = dict(entry_diffs(res['A'], 'A'), **entry_diffs(res['B'], 'B'))
    assert set(diffs) == set(FAMILY), sorted(diffs)
    out = dict(K.provenance('paper/analysis/holm.py', list(K.M5_RESULT.values())),
               family=list(FAMILY), test='intersection-union over entries; TOST for equivalence; one-sided otherwise',
               alphas=list(ALPHAS), predictions={}, holm={})
    for name in FAMILY:
        (kind, x), ent = diffs[name]
        e = {k: {'n': int(len(_values(d))), 'p_t': p_t(d, kind, x), 'p_boot': p_boot(d, kind, x)}
             for k, d in ent.items()}
        out['predictions'][name] = {'rule': [kind, x], 'registered_verdict':
                                    res['A' if name in ('P1', 'P2', 'P3', 'P4') else 'B']['predictions'][name]['verdict'],
                                    'entries': e, 'p_t': iut([v['p_t'] for v in e.values()]),
                                    'p_boot': iut([v['p_boot'] for v in e.values()])}
    for label, fam in (('all six', FAMILY), ('without P5b', tuple(n for n in FAMILY if n != 'P5b'))):
        out['holm'][label] = {}
        for a in ALPHAS:
            r = {kind: holm({n: out['predictions'][n][kind] for n in fam}, a) for kind in ('p_t', 'p_boot')}
            surv = {n: r['p_t']['rejected'][n] and r['p_boot']['rejected'][n] for n in fam}
            # For reference: Bonferroni, every p against alpha / family size.
            bonf = {n: all(out['predictions'][n][kind] is not None and out['predictions'][n][kind] <= a / len(fam)
                           for kind in ('p_t', 'p_boot')) for n in fam}
            out['holm'][label][str(a)] = {'t': r['p_t'], 'bootstrap': r['p_boot'], 'survives': surv,
                                          'all_survive': all(surv.values()), 'bonferroni_survives': bonf}
            K.log('%s, alpha %g: %s' % (label, a, ', '.join('%s %s' % (n, 'yes' if s else 'NO') for n, s in surv.items())))
    for n in FAMILY:
        p = out['predictions'][n]
        K.log('%-4s p_t %.3g  p_boot %.3g' % (n, p['p_t'], p['p_boot']))
    K.write_result('holm', out)


if __name__ == '__main__':
    main()
