#!/usr/bin/env python3
# Telemetry lag: a probe reports a queue only after crossing it.
#   .venv/bin/python tests/test_telemetry_lag.py
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'analysis'))
from telemetry_lag import first_alarm_leads, lag_counts, lag_summary  # noqa: E402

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

# Any alarm series, with a required lead after lag (L samples). Onsets 20, 40.
#   alarm 13: onset 20 in 7, qtime 4.5 -> 2.5 after lag
#   alarm 15: onset 20 in 5, qtime 1   -> 4
#   alarm 25: next onset 40 is 15 > h away: a false alarm at every L
#   alarm 33: onset 40 in 7, qtime 8   -> -1, the report arrives too late
#   alarm 38: onset 40 in 2, qtime 1   -> 1
alarm = np.zeros(50, dtype=bool)
alarm[[13, 15, 25, 33, 38]] = True
qt = np.zeros(50)
qt[[13, 15, 33, 38]] = [4.5, 1, 8, 1]
c = lag_counts(alarm, np.array([20, 40]), qt, h=10, required=(0, 2, 5))
assert (c['bursts'], c['predicted'], c['alarms']) == (2, 2, 5), c
assert c['index_lead'] == [7, 7] and c['lead_after_lag'] == [2.5, -1.0], c
# Bursts go by their first alarm (13 and 33); alarms each by their own report.
assert c['bursts_in_time'] == {0: 1, 2: 1, 5: 0}, c
assert c['alarms_in_time'] == {0: 3, 2: 2, 5: 0}, c
s = lag_summary([c, c])
assert s['bursts'] == 4 and s['share_predicted_in_time'] == 0.5 and s['share_bursts_in_time'] == 0.5
assert s['by_required_lead'][0] == {'precision': 0.6, 'recall': 0.5}, s
assert s['by_required_lead'][2] == {'precision': 0.4, 'recall': 0.5}, s
assert s['lead_after_lag_samples']['median'] == 0.75, s
# No alarms at all: nothing predicted, shares undefined rather than zero.
e = lag_summary([lag_counts(np.zeros(50, dtype=bool), np.array([20]), qt, h=10)])
assert e['predicted'] == 0 and e['share_predicted_in_time'] is None
assert e['share_bursts_in_time'] == 0.0 and e['by_required_lead'][0]['precision'] is None
print('ok')
