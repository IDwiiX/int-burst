#!/usr/bin/env python3
# Paper, Phase 2: the number macros (paper/analysis/numbers.py): formatting,
# and that every \nv{key} the paper uses is defined.
#   .venv/bin/python paper/tests/test_numbers.py
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'analysis'))
import numbers_tex as N  # noqa: E402

# ---- formatting ---------------------------------------------------------------------
assert N.sgn(0.0162) == '+0.016' and N.sgn(-0.2241) == '\\ensuremath{-}0.224' and N.sgn(0.0) == '0.000'
assert N.sgn(-0.0004) == '0.000'                       # no negative zero
assert N.sgn(21.234, 2) == '+21.23' and N.uns(0.8768) == '0.877' and N.uns(4.03, 1) == '4.0'
assert N.pct(0.00453) == '0.45\\%' and N.pct(0.94, 0) == '94\\%'
# The envelope of the two registered intervals: lowest lower end, highest upper end.
iv = {'boot': [0.008, 0.025], 't': [0.007, 0.026]}
assert N.env(iv) == (0.007, 0.026) and N.ci(iv) == '[+0.007, +0.026]'
assert N.ci({'boot': [-0.25, -0.199], 't': [-0.252, -0.196]}) == '[\\ensuremath{-}0.252, \\ensuremath{-}0.196]'

# ---- the store: a key is defined once, with its source ----------------------------------
s = N.Store()
s.put('p1-10-m', '+0.001', 'data/m5-result.json: predictions/P1/intervals/10/mean')
try:
    s.put('p1-10-m', '+0.002', 'x')
    raise AssertionError('a key may be defined only once')
except KeyError:
    pass
try:
    s.put('bad key', '1', 'x')
    raise AssertionError('keys are letters, digits and dashes')
except ValueError:
    pass
tex = s.tex()
assert '\\expandafter\\def\\csname nv@p1-10-m\\endcsname{+0.001}' in tex
assert 'data/m5-result.json: predictions/P1/intervals/10/mean' in tex

# ---- the lane's advantage: one table for all three predictors -----------------------------
# Expected values: the review of 2026-12-31 (handoff, 1.1), read from the same
# files by hand. Columns: send time, in hand, retuned, fresh seeds A, B.
want = {('EWMA+slope', 10): (0.586, 0.091, 0.003, 0.002, 0.007), ('EWMA+slope', 25): (0.314, 0.046, 0.036, 0.027, 0.037),
        ('Holt', 10): (0.564, 0.100, 0.037, 0.041, 0.043), ('Holt', 25): (0.297, 0.047, 0.043, 0.030, 0.040),
        ('LightGBM', 10): (0.670, 0.214, -0.002, -0.006, -0.012), ('LightGBM', 25): (0.306, 0.123, 0.008, 0.031, 0.034)}
got = {(r['label'], r['h']): tuple(r[k]['mean'] for k in ('send', 'hand', 'retuned', 'A', 'B')) for r in N.lane_rows()}
assert got.keys() == want.keys()
for k in want:
    assert all(abs(x - y) < 0.00101 for x, y in zip(got[k], want[k])), (k, got[k])

# ---- the age model: errors over both campaigns, at each clock bound ----------------------
s = N.Store()
N.age(s)
v = {k: x for k, x, _ in s.items}
assert v['am-err-max'] == '0.96' and v['am-err-max-hi'] == '1.84'      # the upper one is PQ's, in Campaign A
assert v['am-err-fa'] == '4.9' and v['am-err-fa-rate'] == '0.4' and v['am-lam'] == '885' and v['am-wrate'] == '21.5'
# FA-egress describes the same moment as FQ: its age is FQ's by definition, not a measurement.
table = open(os.path.join(N.TEX, 'tab_age.tex')).read()
assert 'FA-egress' not in table and table.count('FA, $W') == 2

# ---- E2's own hypotheses, the slow clock, the simulation, the fluid model ---------------
s = N.Store()
for fn in (N.e2, N.clock, N.simulation, N.margins_holm, N.baselines):
    fn(s)
v = {k: x for k, x, _ in s.items}
# The report's verdicts (report/m4_verdicts.tex): three supported, seven not.
assert (v['e2-h1'], v['e2-h2'], v['e2-h3'], v['e2-h4']) == ('supported in part', 'not supported', 'not supported', 'supported')
assert v['ck-slow'] == '2\\%' and v['ho-alpha'] == '0.025'
assert (v['rs-a-fifo'], v['rs-b-fifo'], v['rs-a-prio']) == ('648', '658', '646') and v['rs-read-10'] == '+0.37'
# On the same egress counter LightGBM is ahead of the fluid model (pooled: 0.045 and 0.061).
assert abs(float(v['bl-fleg-vslg-10-m'].split('}')[-1]) - 0.045) < 0.003 and abs(float(v['bl-fleg-vslg-25-m'].split('}')[-1]) - 0.061) < 0.003

# ---- Table 3 sets each baseline beside its natural partner -------------------------------
rows = [l.split(' & ')[0].replace('\\ex', '') for l in open(os.path.join(N.TEX, 'tab_baselines.tex')) if ' & ' in l]
after = lambda a, b: (a, b) in zip(rows, rows[1:])         # a label can occur in both campaigns
assert after('Level rule on the depth, every probe (2\\,ms)', 'Same rule, polled every 100\\,ms')
assert after('LightGBM, \\FAe', 'Fluid model, same counter (egress)') and after('LightGBM, FA', 'Fluid model, same counter (ingress)')
assert not any('1\\,s' in r for r in rows)            # cut for space
# The known wait added to the fluid model stands under the model it corrects; the one-field refits side by side.
assert after('Fluid model, same counter (ingress)', 'Same, projected over the wait too')
assert after('LightGBM, depth alone', 'LightGBM, hop latency alone')

# ---- which fields are old (paper/results/field_time.json) --------------------------------
s = N.Store()
N.fields(s)
v = {k: x for k, x, _ in s.items}
assert (v['fl-dep-10-min'], v['fl-dep-10-max'], v['fl-dep-25-min'], v['fl-dep-25-max']) == ('0.22', '0.46', '0.17', '0.22')
assert v['fl-ing-max'] == '0.013' and v['fl-fix-max'] == '12\\%'
assert (v['fl-lat'], v['fl-found'], v['fl-left']) == ('15.6', '15', '19')
assert (v['fl-false-dep-min'], v['fl-false-dep-max'], v['fl-false-lat-min'], v['fl-false-lat-max']) == ('174', '212', '582', '618')

# ---- every key the paper uses is defined (once the paper exists) ------------------------
TEX = os.path.join(HERE, '..', 'tex')
defined = os.path.join(TEX, 'numbers.tex')
if os.path.exists(defined):
    have = set(re.findall(r'\\csname nv@([A-Za-z0-9-]+)\\endcsname', open(defined).read()))
    used = set()
    for name in os.listdir(TEX):
        if name.endswith('.tex') and name != 'numbers.tex':
            text = re.sub(r'(?<!\\)%.*', '', open(os.path.join(TEX, name)).read())    # TeX comments
            used |= set(re.findall(r'\\nv\{([^}]*)\}', text))
    missing = sorted(used - have)
    assert not missing, 'used but not defined: %s' % missing
print('ok')
