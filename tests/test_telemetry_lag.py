#!/usr/bin/env python3
# Telemetry lag: a probe reports a queue only after crossing it.
#   .venv/bin/python tests/test_telemetry_lag.py
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'analysis'))
from telemetry_lag import first_alarm_leads  # noqa: E402

# Onset at 20; alarms (outside bursts) at 13 and 15; h = 10 -> first alarm 13,
# index lead 7. The alarm probe waited 4.5 samples in the queue, so it is
# available 2.5 samples before the onset probe is sent.
alarm = np.zeros(30, dtype=bool)
alarm[[13, 15]] = True
qt = np.zeros(30)
qt[13] = 4.5
r = first_alarm_leads(alarm, [20], qt, h=10)
assert r == [(20, 13, 7, 4.5, 2.5)], r
# No alarm in [o-h, o): the burst is missed and not listed.
assert first_alarm_leads(alarm, [29], qt, h=5) == []
# Window clipped at the start of the series.
alarm2 = np.zeros(10, dtype=bool)
alarm2[0] = True
assert first_alarm_leads(alarm2, [3], np.ones(10), h=10) == [(3, 0, 3, 1.0, 2.0)]
print('ok')
