#!/usr/bin/env python3
# GRU input windows: the last 32 samples of the row's own run, nothing later.
#   .venv/bin/python tests/test_ml_gru.py
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'analysis', 'ml'))
from cv import windows  # noqa: E402
from features import FEATURE_NAMES, RAW  # noqa: E402
from gru import WINDOW, window_index  # noqa: E402

# Two runs of 40 and 50 samples laid end to end; rows at samples 0, 5, 39 of the
# first run and 0, 31, 49 of the second (global 40, 71, 89).
pos = np.array([0, 5, 39, 40, 71, 89])
start = np.array([0, 0, 0, 40, 40, 40])
idx = window_index(pos, start)
assert idx.shape == (6, WINDOW)
assert (idx[:, -1] == pos).all()                         # the window ends at the row itself
assert (idx <= pos[:, None]).all()                       # nothing from the future
assert (idx >= start[:, None]).all()                     # nothing from the previous run
assert list(idx[1]) == [0] * (WINDOW - 6) + [0, 1, 2, 3, 4, 5]     # padded with the first sample
assert list(idx[2]) == list(range(8, 40))
assert list(idx[3]) == [40] * WINDOW
assert list(idx[4]) == list(range(40, 72))

# windows(): raw channels are the lag-0 columns; rows are the out-of-burst
# samples, addressed by their position in the concatenated runs.
cols = [FEATURE_NAMES.index(c + '_lag0') for c in RAW]
rng = np.random.default_rng(0)
runs = []
for n in (40, 50):
    in_burst = np.zeros(n, dtype=bool)
    in_burst[10:15] = True
    runs.append({'X': rng.random((n, len(FEATURE_NAMES))).astype(np.float32),
                 'q': np.zeros(n), 'in_burst': in_burst})
w = windows(runs)
assert w['raw'].shape == (90, 4) and len(w['pos']) == 80
assert np.array_equal(w['raw'][40:], runs[1]['X'][:, cols])
assert list(w['pos'][:12]) == list(range(10)) + [15, 16] and w['pos'][35] == 40
assert set(w['start']) == {0, 40} and (w['start'][35:] == 40).all()
print('ok')
