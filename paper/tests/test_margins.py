#!/usr/bin/env python3
# Paper, Phase 1: the shared helpers (paper/analysis/common.py) and the margin
# sensitivity (paper/analysis/margins.py) on hand-made numbers.
#   .venv/bin/python paper/tests/test_margins.py
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'analysis'))
import common as K  # noqa: E402
import margins as M  # noqa: E402

# ---- provenance ---------------------------------------------------------------
p = K.provenance('paper/analysis/x.py', ['data/a.json'])
assert p['exploratory'] is True and p['changes_registered_verdict'] is False
assert p['script'] == 'paper/analysis/x.py' and p['inputs'] == ['data/a.json'] and len(p['commit']) == 40

# ---- margins: the registered rule at another margin -------------------------
iv = {'n': 20, 'mean': 0.03, 'boot': [0.014, 0.048], 't': [0.012, 0.0494]}
assert M.critical_margin(iv, 'within') == 0.0494
assert M.holds(iv, 'within', 0.05) and M.holds(iv, 'within', 0.0494) and not M.holds(iv, 'within', 0.03)
ni = {'n': 20, 'mean': 0.016, 'boot': [0.008, 0.025], 't': [0.007, 0.026]}
assert M.critical_margin(ni, 'noninferior') == 0.0          # lower ends above 0: any margin > 0
assert all(M.holds(ni, 'noninferior', m) for m in M.MARGINS)
neg = {'n': 20, 'mean': -0.01, 'boot': [-0.02, 0.0], 't': [-0.026, 0.006]}
assert abs(M.critical_margin(neg, 'noninferior') - 0.026) < 1e-12
assert M.holds(neg, 'noninferior', 0.03) and not M.holds(neg, 'noninferior', 0.026)   # strict
assert not M.holds({'n': 1, 'mean': 0.0, 'boot': [0, 0], 't': None}, 'within', 0.1)

print('ok')
