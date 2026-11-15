#!/usr/bin/env python3
# Telemetry lag: a probe reports a queue only after crossing it.
#   .venv/bin/python tests/test_telemetry_lag.py
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'analysis'))
from telemetry_lag import (alarm_episodes, first_alarm_leads, lag_counts, lag_report,  # noqa: E402
                           lag_score, lag_summary)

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

# lag_score is the one scorer behind all of the above. It takes times in any one
# unit: when each alarm's probe was sent, how long its report took, the onsets
# (the deadlines) and the horizon. Same case as above in ms (2 ms per sample).
sent = np.array([13, 15, 25, 33, 38]) * 2.0
lag = np.array([4.5, 1, 0, 8, 1]) * 2.0
k = lag_score(sent, lag, np.array([20, 40]) * 2.0, h=20.0, required=(0, 4, 10))
assert (k['bursts'], k['alarms'], k['predicted'], k['tp_alarms']) == (2, 5, 2, 4), k
assert k['first_alarm'] == [0, 3] and k['lead'] == [14.0, 14.0], k
assert k['lead_after_lag'] == [5.0, -2.0], k
assert k['bursts_in_time'] == {0: 1, 4: 1, 10: 0} and k['alarms_in_time'] == {0: 3, 4: 2, 10: 0}, k
# A report that lands exactly on the deadline is not in time.
k0 = lag_score(np.array([10.0]), np.array([6.0]), np.array([16.0]), h=10.0)
assert k0['predicted'] == 1 and k0['bursts_in_time'] == {0: 0} and k0['alarms_in_time'] == {0: 0}
# An alarm sent at the onset or later predicts nothing; one sent h before it does.
k1 = lag_score(np.array([6.0, 16.0]), np.zeros(2), np.array([16.0]), h=10.0)
assert (k1['tp_alarms'], k1['predicted'], k1['lead']) == (1, 1, [10.0]), k1
# lag_report pools runs: send-index and lag-adjusted precision / recall / F1,
# in-time share, and lead after lag converted to ms.
rep = lag_report([k, k], unit_ms=1.0)
assert rep['precision'] == 0.8 and rep['recall'] == 1.0, rep
assert rep['lag_precision'] == 0.6 and rep['lag_recall'] == 0.5, rep
assert abs(rep['lag_f1'] - 2 * 0.6 * 0.5 / 1.1) < 1e-12 and rep['in_time_share'] == 0.5, rep
assert rep['lead_after_lag_ms']['median'] == 1.5 and rep['lead_after_lag_ms']['n'] == 4, rep
rep2 = lag_report([lag_score(sent / 2, lag / 2, np.array([20, 40]), h=10)], unit_ms=2.0)
assert rep2['lead_after_lag_ms']['median'] == 1.5 and rep2['lag_f1'] == rep['lag_f1'], rep2
# Nothing alarmed: precision undefined, recall 0, F1 undefined.
rep3 = lag_report([lag_score(np.array([]), np.array([]), np.array([16.0]), h=10.0)], unit_ms=1.0)
assert rep3['lag_precision'] is None and rep3['lag_recall'] == 0.0 and rep3['lag_f1'] is None, rep3
assert rep3['in_time_share'] is None and rep3['lead_after_lag_ms'] == {'n': 0}, rep3
# Alarm episodes: alarm samples less than `gap` apart are one episode (the rule
# that merges bursts). Times in ms, gap 100: 0-2-4 | 104 (exactly 100 after 4
# starts a new one) | 150 joins 104 | 400.
assert alarm_episodes(np.array([0.0, 2, 4, 104, 150, 400]), gap=100.0) == 3
assert alarm_episodes(np.array([]), gap=100.0) == 0 and alarm_episodes(np.array([5.0]), gap=100.0) == 1
print('ok')
