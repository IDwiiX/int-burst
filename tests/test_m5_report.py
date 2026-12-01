#!/usr/bin/env python3
# The final report's material (analysis/m5/report_m5.py): number formatting,
# the robustness flags the text quotes, and, where the committed result files
# are present, that the tables and data/m5-report.json carry their numbers.
#   .venv/bin/python tests/test_m5_report.py
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.join(HERE, '..')
sys.path.insert(0, os.path.join(REPO, 'analysis', 'm5'))
import report_m5 as R  # noqa: E402

# ---- formatting ------------------------------------------------------------------
assert R.raw(0.0164) == '+0.016' and R.raw(-0.0164) == '-0.016'
assert R.raw(-0.0004) == '-0.000', 'a negative number keeps its sign when it rounds to 0'
assert R.raw(21.2276, 2) == '+21.23' and R.raw(0.5, 1, sign=False) == '0.5'
assert R.num(None) == '--' and R.num(0.25) == '$+0.250$'
assert R.ci([-0.0204, 0.0101]) == '$[-0.020, +0.010]$'
assert R.pct(0.159) == '16\\%' and R.pct(None) == '--'

# ---- envelope and flags ----------------------------------------------------------
iv = {'n': 20, 'mean': 0.031, 'boot': [0.014, 0.048], 't': [0.012, 0.049]}
assert R.envelope(iv) == [0.012, 0.049]
assert not R.leaves(iv, 0.05)
assert R.leaves(dict(iv, t=[0.012, 0.0501]), 0.05)
assert R.leaves(dict(iv, boot=[-0.052, 0.0], t=[-0.04, 0.0]), 0.05)
assert R.leaves(dict(iv, boot=None, t=None), 0.05), 'no interval: not inside the margin'
assert not R.lower_at_most(iv, 0.0) and R.lower_at_most(dict(iv, t=[0.0, 0.03]), 0.0)
assert R.upper_at_least(dict(iv, boot=[-0.1, 0.0]), 0.0) and not R.upper_at_least(dict(iv, boot=[-0.1, -0.01], t=[-0.1, -0.02]), 0.0)

# ---- robustness lists over settings, from made-up results -------------------------
def res(vals):
    """vals: {(setting, h): (lo, hi)} for PQ-FQ; both intervals the same."""
    return {'settings': {s: {h: {'contrasts': {'PQ-FQ': {'n': 20, 'mean': (lo + hi) / 2, 'boot': [lo, hi], 't': [lo, hi]}}}
                             for (s2, h), (lo, hi) in vals.items() if s2 == s}
                         for s in {s for s, _ in vals}}}


r = res({('primary', '10'): (-0.02, 0.01), ('Holt', '10'): (0.02, 0.058), ('Holt', '25'): (0.01, 0.04)})
assert R.flagged(r, 'PQ-FQ', lambda iv: R.leaves(iv, 0.05)) == [('Holt', '10')]
assert R.flagged(r, 'PQ-FQ', lambda iv: R.leaves(iv, 0.05), skip=('primary', 'Holt')) == []

# ---- the committed result files, if present ---------------------------------------
os.chdir(REPO)
if all(os.path.exists(p) for p in R.INPUTS):
    out = R.build()
    tex, nums = out['tex'], out['numbers']
    assert set(tex) == set(R.TABLES), sorted(tex)
    a, b = R.load('data/m5-result.json'), R.load('data/m5b-result.json')
    # Every prediction's verdict and every judged interval are in the table.
    for res_, names in ((a, ('P1', 'P2', 'P3', 'P4')), (b, ('P5', 'P5b'))):
        for name in names:
            p = res_['predictions'][name]
            assert p['verdict'] in tex['m5_predictions.tex']
            ivs = [p['intervals']] if p['contrast'] is None else list(p['intervals'].values())
            nd = 2 if p['contrast'] is None else 3
            for iv in ivs:
                assert R.ci(iv['boot'], nd) in tex['m5_predictions.tex'] and R.ci(iv['t'], nd) in tex['m5_predictions.tex']
    assert tex['m5_predictions.tex'].count('PASS') == 6
    # The flags in data/m5-report.json are those of the result files.
    sec = nums['m5_secondary']
    pq = [tuple(x) for x in sec['PQ-FQ leaves +-0.05']]
    want = [(s, h) for s in R.SETTING_ORDER[1:] for h in ('10', '25')
            if R.leaves(a['result']['settings'][s][h]['contrasts']['PQ-FQ'], 0.05)]
    assert pq == want and len(pq) > 0, (pq, want)
    p5b = [tuple(x) for x in sec['FAe-FQ lower end <= 0 (P5b rule fails)']]
    assert p5b == [(s, h) for s in R.SETTING_ORDER[1:] for h in ('10', '25')
                   if R.lower_at_most(b['result']['settings'][s][h]['contrasts']['FAe-FQ'], 0.0)]
    for k in ('A PA-FA h=10 primary', 'A PA-PQ h=25 primary', 'B FAe-FA h=25 lead >= 5 ms'):
        assert k in sec['secondary intervals'], k
    assert nums['m5_superseded_equivalence']['label'] == 'exploratory'
    assert nums['m5_predictions']['label'] == 'pre-registered'
    # Milestone 3: the recorded in-time shares are those the recompute reproduced.
    for part in ('train', 'test'):
        for row in R.load('data/m3-deadline.json')['parts'][part]['rows']:
            assert row['reproduces_recorded']
            assert R.pct(row['old']['in_time_share_predicted']) in tex['m3_deadline.tex']
    # Every table says, in its header comment, which kind its numbers are.
    for name, t in tex.items():
        head = ''.join(line for line in t.splitlines(True) if line.startswith('%'))
        assert head and ('pre-registered' in head or 'exploratory' in head), name
    assert 'exploratory' in tex['m3_deadline.tex'] and 'pre-registered' in tex['m3_deadline.tex']
    assert 'exploratory' in tex['m4_inhand.tex'] and 'pre-registered' in tex['m4_inhand.tex']
print('ok')
