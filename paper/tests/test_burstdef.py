#!/usr/bin/env python3
# Paper, Phase 1, item 6: the burst definition changed one parameter at a time
# (paper/analysis/burstdef.py), on a hand-made run.
#   .venv/bin/python paper/tests/test_burstdef.py
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, '..', 'analysis'))
import burstdef as BD  # noqa: E402
import common as K  # noqa: E402
import truth as T  # noqa: E402
from test_age_model import OFF, hops  # noqa: E402

n = 600
w = np.zeros(n, dtype=int)
w[100:104] = 22            # 4 samples (8 ms) at 22: a burst only with k = 3
w[200:260] = 22            # 120 ms at 22: a burst unless Q = 25
w[300:340] = 30            # 80 ms at 30, starting 80 ms after the last one ended
g = hops(n, 0, w)
prep = lambda: K.C.prepare(g, n, 2.0, bsent_t0_ns=OFF)
assert (T.Q, T.K, T.MERGE) == (20, 5, 50)
# Registered: one burst. The 8 ms one is too short, and the gap from sample 260
# to sample 300 is 80 ms < 100 ms, so the other two are merged.
assert prep()['bursts'] == 1
with BD.definition(Q=25):
    assert (T.Q, T.K, T.MERGE) == (25, 5, 50) and prep()['bursts'] == 1   # only the 30s
with BD.definition(k=3):
    assert prep()['bursts'] == 2                                         # the 8 ms one counts
with BD.definition(m=25):
    assert prep()['bursts'] == 2                                         # 80 ms gap no longer merged
assert (T.Q, T.K, T.MERGE) == (20, 5, 50)                                # restored
# Restored after an error, too.
try:
    with BD.definition(Q=15):
        raise RuntimeError
except RuntimeError:
    pass
assert T.Q == 20
# The settings: the registered one and one change at a time.
names = [s['name'] for s in BD.SETTINGS]
assert names[0] == 'registered' and len(names) == 7 and len(set(names)) == 7
assert all(sum(s[p] != d for p, d in (('Q', 20), ('k', 5), ('m', 50))) == (0 if s['name'] == 'registered' else 1)
           for s in BD.SETTINGS)
print('ok')
