#!/usr/bin/env python3
# Paper, Phase 1, item 9: probes thinned offline (paper/analysis/sampling.py),
# on a hand-made run.
#   .venv/bin/python paper/tests/test_sampling.py
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, '..', 'analysis'))
import common as K  # noqa: E402
import sampling as SM  # noqa: E402
from test_age_model import OFF, hops  # noqa: E402

n = 600
w = np.zeros(n, dtype=int)
w[200:300] = 30
g = hops(n, 0, w)
g['arr_cnt'] = (3 * np.arange(n)).astype(np.int64)       # 3 data packets per 2 ms: 1500 pkt/s
g = g.drop(index=[205]).reset_index(drop=True)            # one probe lost
full = K.C.prepare(g, n, 2.0, bsent_t0_ns=OFF)

t = SM.thin(g, n, 2.0, 5)
# Every 5th probe: 120 samples of 10 ms; sample i is probe 5i.
assert t['n'] == 120 and t['period_ms'] == 10.0
assert np.allclose(t['send_s'][:4], [0.0, 10.0, 20.0, 30.0])
assert np.array_equal(t['sig']['W'], full['sig']['W'][::5])
# Ground truth stays the full-rate one, on the same clock.
for b in K.C.BOUNDS:
    assert np.allclose(t['onsets_ms'][b], full['onsets_ms'][b]) and np.allclose(t['ends_ms'][b], full['ends_ms'][b])
assert t['bursts'] == full['bursts'] == 1
# Probes sent inside the burst, as placed with each bound.
assert np.array_equal(t['in_burst_s']['lo'], full['in_burst_s']['lo'][::5])
# The arrival rate is rebuilt from the kept probes: 15 packets per 10 ms.
assert np.allclose(t['sig']['rate'][2:], 1500.0)
# Probe 205 is lost, so sample 41 is not received; nothing else is.
assert not t['recv_s'][41] and t['recv_s'].sum() == 119
# Thinning by 1 is the full run.
one = SM.thin(g, n, 2.0, 1)
assert np.array_equal(one['sig']['V'], full['sig']['V']) and np.array_equal(one['in_burst_s']['hi'], full['in_burst_s']['hi'])
# Horizons stay in ms: 20 ms at 10 ms per sample is h = 2 samples.
assert SM.h_samples(10, 5) == 2.0 and SM.h_samples(25, 2) == 12.5
print('ok')
