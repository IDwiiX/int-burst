#!/usr/bin/env python3
# Telemetry lag at s1: a probe reports the queue depth it sees when it leaves
# the queue, so its report reaches the collector at least its own queueing
# delay (qtime) after it was sent. Lead times elsewhere count samples by send
# index; this script measures how much of that lead the lag uses up.
#   .venv/bin/python analysis/telemetry_lag.py [--split data/split.json] [--part train]
#       [--Q 20 --k 5 --merge 50 --h 10 --alpha 0.2] [--out data/m2-lag-train.json]
# Per part of the split (training runs by default; nothing here is tuned):
#   qtime of probes reading depth Q, and of onset probes, in samples
#   for EWMA+slope at h: per predicted burst, index lead = onset - first alarm,
#   and lead_after_lag = index lead - qtime(first alarm), i.e. how long before
#   the onset probe is sent the alarm probe's report can be in hand. Path delay
#   after s1 is ignored, so this is an upper bound.
# lag_counts() and lag_summary() do the same for any alarm series (Milestone 3)
# and add precision and recall against a required lead after lag, L samples.
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from analyze import ewma_alarms, label_bursts, load_series, nominal_period_ms  # noqa: E402


def first_alarm_leads(alarm, onsets, qtime_samples, h):
    """Per predicted onset o: (o, first alarm a in [o-h, o), o-a, qtime[a], o-a-qtime[a])."""
    out = []
    for o in onsets:
        lo = max(0, o - h)
        w = np.flatnonzero(alarm[lo:o])
        if len(w):
            a = lo + int(w[0])
            q = float(qtime_samples[a])
            out.append((int(o), a, int(o - a), q, float(o - a - q)))
    return out


def in_time(lead_after_lag, L):
    """Required lead L samples after lag; L = 0 means strictly before the onset
    probe is sent."""
    x = np.asarray(lead_after_lag, dtype=float)
    return x > 0 if L == 0 else x >= L


def lag_counts(alarm, onsets, qtime_samples, h, required=(0, 2, 5, 10)):
    """Poolable counts for one run and any boolean alarm series (in-burst samples
    already cleared). The s1 queue is FIFO, so the first alarm in [o-h, o) is
    also the first whose report is in hand.
    bursts_in_time[L]: bursts whose first alarm leaves a lead after lag of L.
    alarms_in_time[L]: alarms followed by an onset within h that their own
    report precedes by L."""
    alarm = np.asarray(alarm, dtype=bool)
    onsets = np.asarray(onsets, dtype=int)
    leads = first_alarm_leads(alarm, onsets, qtime_samples, h)
    after = np.array([x[4] for x in leads])
    at = np.flatnonzero(alarm)
    nxt = np.searchsorted(onsets, at, side='right')
    ok = nxt < len(onsets)
    idx = onsets[nxt[ok]] - at[ok]
    a_after = (idx - np.asarray(qtime_samples, dtype=float)[at[ok]])[idx <= h]
    return {'bursts': len(onsets), 'predicted': len(leads), 'alarms': len(at),
            'index_lead': [x[2] for x in leads], 'lead_after_lag': [x[4] for x in leads],
            'bursts_in_time': {L: int(in_time(after, L).sum()) for L in required},
            'alarms_in_time': {L: int(in_time(a_after, L).sum()) for L in required}}


def lag_summary(counts):
    """Pool lag_counts() over runs."""
    tot = {k: sum(c[k] for c in counts) for k in ('bursts', 'predicted', 'alarms')}
    after = [x for c in counts for x in c['lead_after_lag']]
    index = [x for c in counts for x in c['index_lead']]
    div = lambda a, b: a / b if b else None
    res = dict(tot, index_lead_samples=stats(index), lead_after_lag_samples=stats(after),
               share_predicted_in_time=div(int(in_time(after, 0).sum()), tot['predicted']),
               share_bursts_in_time=div(int(in_time(after, 0).sum()), tot['bursts']),
               by_required_lead={})
    for L in (counts[0]['bursts_in_time'] if counts else ()):
        res['by_required_lead'][L] = {
            'precision': div(sum(c['alarms_in_time'][L] for c in counts), tot['alarms']),
            'recall': div(sum(c['bursts_in_time'][L] for c in counts), tot['bursts'])}
    return res


def stats(x):
    x = np.asarray(x, dtype=float)
    return {'n': int(len(x)), 'median': float(np.median(x)), 'p10': float(np.percentile(x, 10)),
            'p90': float(np.percentile(x, 90))} if len(x) else {'n': 0}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--split', default='data/split.json')
    ap.add_argument('--part', choices=['train', 'test'], default='train')
    ap.add_argument('--Q', type=int, default=20)
    ap.add_argument('--k', type=int, default=5)
    ap.add_argument('--merge', type=int, default=50)
    ap.add_argument('--h', type=int, default=10)
    ap.add_argument('--alpha', type=float, default=0.2)
    ap.add_argument('--out')
    a = ap.parse_args()

    runs = json.load(open(a.split))[a.part]
    qt_at_q, qt_onset, leads = [], [], []
    for p in runs:
        s, _ = load_series(pd.read_csv(p + '.csv'), 0)
        q = s['qdepth'].to_numpy()
        qt = s['qtime_us'].to_numpy() / (1000.0 * nominal_period_ms(p + '.csv'))
        in_burst, onsets, _ = label_bursts(q, a.Q, a.k, a.merge)
        qt_at_q += list(qt[q == a.Q])
        qt_onset += list(qt[onsets])
        alarm = ewma_alarms(q, a.Q, a.h, a.alpha) & ~in_burst
        leads += first_alarm_leads(alarm, onsets, qt, a.h)

    after = [x[4] for x in leads]
    res = {'part': a.part, 'runs': len(runs), 'Q': a.Q, 'h': a.h, 'alpha': a.alpha,
           'qtime_samples_at_Q': stats(qt_at_q), 'qtime_samples_at_onset': stats(qt_onset),
           'predicted_bursts': len(leads), 'index_lead_samples': stats([x[2] for x in leads]),
           'alarm_qtime_samples': stats([x[3] for x in leads]),
           'lead_after_lag_samples': stats(after),
           'share_lead_after_lag_positive': float(np.mean(np.array(after) > 0)) if after else None}
    out = a.out or 'data/m2-lag-%s.json' % a.part
    with open(out, 'w') as f:
        json.dump(res, f, indent=2)
    fmt = lambda d: 'median %.1f (p10 %.1f, p90 %.1f, n %d)' % (d['median'], d['p10'], d['p90'], d['n'])
    print('%s, %d runs' % (a.part, len(runs)))
    print('qtime at depth %d:   %s samples' % (a.Q, fmt(res['qtime_samples_at_Q'])))
    print('qtime at onset:      %s' % fmt(res['qtime_samples_at_onset']))
    print('EWMA+slope h=%d, %d predicted bursts' % (a.h, len(leads)))
    print('  index lead:        %s' % fmt(res['index_lead_samples']))
    print('  alarm probe qtime: %s' % fmt(res['alarm_qtime_samples']))
    print('  lead after lag:    %s; > 0 for %.0f%%'
          % (fmt(res['lead_after_lag_samples']), 100 * res['share_lead_after_lag_positive']))
    print('wrote %s' % out)


if __name__ == '__main__':
    main()
