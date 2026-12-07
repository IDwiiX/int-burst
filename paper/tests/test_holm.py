#!/usr/bin/env python3
# Paper, Phase 1: the Holm correction (paper/analysis/holm.py): p-values that
# match the registered intervals, and the step-down, on hand-made numbers.
#   .venv/bin/python paper/tests/test_holm.py
import os
import sys

import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'analysis'))
import common as K  # noqa: E402
import holm as H  # noqa: E402

# ---- p-values that match the registered intervals -----------------------------
rng = np.random.default_rng(1)
d = {s: float(x) for s, x in enumerate(rng.normal(0.02, 0.02, 20))}
v = np.array(list(d.values()))
n, se = len(v), v.std(ddof=1) / np.sqrt(len(v))
lo_t = v.mean() - stats.t.ppf(0.975, n - 1) * se
# At the t interval's lower end, the one-sided t p-value is exactly 0.025.
assert abs(H.p_t(d, 'above', lo_t) - 0.025) < 1e-9
assert H.p_t(d, 'above', lo_t - 0.001) < 0.025 < H.p_t(d, 'above', lo_t + 0.001)
assert abs(H.p_t(d, 'below', 1.0) - stats.t.cdf((v.mean() - 1.0) / se, n - 1)) < 1e-12
# Equivalence (TOST) is the larger of the two one-sided p-values.
assert H.p_t(d, 'within', 0.05) == max(H.p_t(d, 'above', -0.05), H.p_t(d, 'below', 0.05))
assert H.p_t(d, 'noninferior', 0.05) == H.p_t(d, 'above', -0.05)
# The bootstrap p-value uses the registered resamples: below 0.025 when the
# percentile interval's lower end clears the boundary, above it when it does not.
ci = K.E.paired_ci(d, '>')['ci']
assert H.p_boot(d, 'above', ci[0] - 1e-4) < 0.025 < H.p_boot(d, 'above', ci[0] + 1e-3)
assert H.p_boot(d, 'below', ci[1] + 1e-4) < 0.025 < H.p_boot(d, 'below', ci[1] - 1e-3)
assert H.p_boot({0: 1.0, 1: 1.0}, 'above', 0.0) == 1 / 10001     # never on the wrong side: (0 + 1) / (B + 1)
assert H.p_t({0: 0.1, 1: None}, 'above', 0.0) is None              # fewer than 2 seeds: no p-value

# ---- Holm --------------------------------------------------------------------
r = H.holm({'a': 0.01, 'b': 0.04, 'c': 0.03, 'd': 0.005}, 0.05)
# Sorted 0.005, 0.01, 0.03, 0.04 against 0.05/4, 0.05/3, 0.05/2, 0.05/1: stops at 0.03.
assert r['rejected'] == {'a': True, 'b': False, 'c': False, 'd': True}
assert np.allclose([r['adjusted'][k] for k in 'dacb'], [0.02, 0.03, 0.06, 0.06])
assert H.holm({'a': 0.02, 'b': 0.001}, 0.025)['rejected'] == {'a': True, 'b': True}
assert H.holm({'a': 0.03, 'b': 0.001}, 0.025)['rejected'] == {'a': False, 'b': True}
assert H.holm({'a': None, 'b': 0.001}, 0.025)['rejected'] == {'a': False, 'b': True}

# An intersection-union prediction: its p-value is the largest of its entries'.
assert H.iut([0.001, 0.02, None]) is None and H.iut([0.001, 0.02]) == 0.02
print('ok')
