#!/usr/bin/env python3
# The Milestone 4 report material (analysis/m4/report_m4.py): how comparisons
# are summarised for the verdict table, the check without given seeds, and the
# two LaTeX tables. Made-up comparisons; the result file is only used, if it
# is there, to check that every registered verdict gets its row.
#   .venv/bin/python tests/test_m4_report.py
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'analysis', 'm4'))
import evaluate_m4 as E  # noqa: E402
import report_m4 as R  # noqa: E402


def comp(hyp, mean, ci, supported, per_seed=None, **tags):
    return dict(tags, hypothesis=hyp, what='x', mean=mean, ci=ci, n=10, side='>', supported=supported,
                per_seed=per_seed or {})


comps = [comp('H4', 0.10, [0.08, 0.12], True, h=25, bound='lo', predictor='holt'),
         comp('H4', 0.07, [0.05, 0.09], True, h=25, bound='hi', predictor='holt'),
         comp('H4', 0.02, [-0.01, 0.04], False, h=25, bound='lo', predictor='lgbm'),
         comp('H4', 0.03, [0.01, 0.05], True, h=25, bound='hi', predictor='lgbm'),
         comp('H3', -0.02, [-0.03, -0.01], False, h=25, bound='lo', transport='fifo')]

# ---- select and span: the range of the means and the envelope of the intervals
assert len(R.select(comps, 'H4')) == 4 and len(R.select(comps, 'H4', predictor='holt')) == 2
assert R.select(comps, 'H4', predictor='holt', bound='hi')[0]['mean'] == 0.07
s = R.span(R.select(comps, 'H4', predictor='holt'))
assert s == {'mean': [0.07, 0.10], 'ci': [0.05, 0.12], 'supported': True, 'comparisons': 2, 'n': 10}
s = R.span(R.select(comps, 'H4', predictor='lgbm'))
assert s['ci'] == [-0.01, 0.05] and not s['supported']            # one comparison fails: the cell fails
try:
    R.span([])
    raise SystemExit('an empty selection must not pass silently')
except ValueError:
    pass

# ---- the same comparison without some seeds (exploratory) -------------------
d = {str(s): v for s, v in zip(range(201, 211), [0.30, 0.31, 0.29, 0.33, 0.28, 0.30, 0.32, 0.31, 0.05, 0.02])}
c = comp('H1 predictors', 0.251, [0.18, 0.31], True, per_seed=d, h=25)
w = R.without(c, (209, 210))
assert w['n'] == 8 and abs(w['mean'] - 0.305) < 1e-12 and w['supported'] and w['ci'][0] > 0.29
assert w == E.paired_ci({k: v for k, v in d.items() if k not in ('209', '210')}, '>')
assert R.without(c, ())['n'] == 10
c2 = dict(c, per_seed=dict(d, **{'203': None}))                   # a seed without the metric stays out
assert R.without(c2, (209, 210))['n'] == 7

# ---- number formats ---------------------------------------------------------
assert R.sg(0.2774) == '$+0.277$' and R.sg(-0.0012) == '$-0.001$' and R.sg(3.52, 1) == '$+3.5$'
assert R.cell({'mean': [0.277, 0.314], 'ci': [0.246, 0.345], 'supported': True}) == \
    r'\textbf{\boldmath $+0.277$ to $+0.314$ [$+0.246$, $+0.345$]}'
assert R.cell({'mean': [0.02, 0.02], 'ci': [-0.01, 0.05], 'supported': False}) == r'$+0.020$ [$-0.010$, $+0.050$]'
assert R.cell({'mean': [-2.31, 0.5], 'ci': [-3.0, 1.2], 'supported': False}, 1) == r'$-2.3$ to $+0.5$ [$-3.0$, $+1.2$]'
assert R.parts({'mean': [-2.31, 0.5], 'ci': [-3.0, 1.2]}, 1) == (r'$-2.3$ to $+0.5$', r'[$-3.0$, $+1.2$]')
assert R.bold('x', True) == r'\textbf{\boldmath x}' and R.bold('x', False) == 'x'

# ---- the tables on the recorded result, if it is in the checkout ------------
path = os.path.join(HERE, '..', 'data', 'm4-test.json')
if os.path.exists(path):
    res = json.load(open(path))
    tex = R.verdict_table(res)
    for name, v in res['verdicts'].items():
        head = [ln for ln in tex.splitlines() if R.verdict_label(name) + ':' in ln]
        assert len(head) == 1, name
        assert ('not supported' in head[0]) == (not v['supported']), name
    # header, 10 verdict lines, and per comparison one row (not per predictor,
    # or pooled shares) or two (means, then intervals)
    assert tex.count(r'\\') == 1 + 10 + (1 + 1 + 3) + 2 * (2 + 6 + 1), tex.count(r'\\')
    assert tex.rstrip().endswith(r'\end{tabular}')
    tex = R.results_table(res)
    assert tex.count('n/a (no in-time warning possible)') == 2          # FQ and FA at h = 10
    assert tex.count('LightGBM') == 2 + 1 + 4 + 2                      # h = 10: PQ PA and PA-rate; h = 25: four cells and two ablations
    num = R.numbers(res)
    assert num['ceiling']['fifo']['10']['lo'] == [res['ceiling']['fifo']['10']['lo'][k] for k in ('warnable', 'bursts')]
    assert set(num['without_seeds']['seeds']) == {101, 119} and num['without_seeds']['exploratory']
    for r in num['without_seeds']['comparisons']:
        assert r['n'] == 8
print('ok')
