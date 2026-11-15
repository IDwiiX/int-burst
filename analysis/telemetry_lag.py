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
# lag_score() is the one lag-adjusted scorer: an alarm is a true positive only
# if its report is in hand before the deadline. lag_counts() / lag_summary()
# (sample units, Milestone 3) and lag_report() (Milestone 4: lag-adjusted
# precision, recall and F1, in-time share, lead after lag in ms) all use it.
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from analyze import ewma_alarms, label_bursts, load_series, nominal_period_ms  # noqa: E402


def in_time(lead_after_lag, L):
    """Required lead L after lag; L = 0 means strictly before the deadline."""
    x = np.asarray(lead_after_lag, dtype=float)
    return x > 0 if L == 0 else x >= L


def lag_score(sent, lag, onsets, h, required=(0,)):
    """The lag-adjusted scorer; everything else in this file and in Milestones
    3 and 4 goes through it. All times share one unit (samples or ms).
      sent[j]  when alarm j's probe was sent, ascending; alarms whose probe was
               sent inside a burst are already removed
      lag[j]   how long that probe's report took to be in hand
      onsets   burst onset times, ascending: the deadlines
      h        horizon
    An alarm is a send-index true positive if the next onset after it is at
    most h away, and a lag-adjusted one only if its report is also in hand
    before that onset: lead after lag = (onset - sent) - lag > 0, or >= L for a
    required lead L. A burst is predicted if an alarm was sent in [onset-h,
    onset); it goes by the first such alarm, which is also the first report in
    hand because probes do not overtake each other.
    Returns counts that lag_summary() and lag_report() pool over runs."""
    sent = np.asarray(sent, dtype=float)
    lag = np.asarray(lag, dtype=float)
    onsets = np.asarray(onsets, dtype=float)
    nxt = np.searchsorted(onsets, sent, side='right')       # next onset strictly after
    ok = nxt < len(onsets)
    lead = onsets[nxt[ok]] - sent[ok]
    tp = lead <= h
    a_after = (lead - lag[ok])[tp]
    first, b_lead, b_after = [], [], []
    for o in onsets:
        j = int(np.searchsorted(sent, o - h, side='left'))
        if j < len(sent) and sent[j] < o:
            first.append(j)
            b_lead.append(float(o - sent[j]))
            b_after.append(float(o - sent[j] - lag[j]))
    return {'bursts': len(onsets), 'alarms': len(sent), 'predicted': len(first),
            'tp_alarms': int(tp.sum()), 'first_alarm': first, 'lead': b_lead,
            'lead_after_lag': b_after,
            'bursts_in_time': {L: int(in_time(b_after, L).sum()) for L in required},
            'alarms_in_time': {L: int(in_time(a_after, L).sum()) for L in required}}


def alarm_episodes(sent, gap):
    """Number of alarm episodes: alarm samples less than `gap` apart (same unit
    as `sent`, ascending) count once. "Alarms" elsewhere are alarm samples."""
    sent = np.asarray(sent, dtype=float)
    return int(len(sent) > 0) + int(np.sum(np.diff(sent) >= gap))

def _f1(p, r):
    return None if p is None or r is None else (0.0 if p + r == 0 else 2 * p * r / (p + r))


def lag_report(counts, unit_ms):
    """Pool lag_score() counts over runs into the reported metrics. unit_ms: ms
    per time unit of the scores (the probe period for sample units, 1 for ms)."""
    tot = {k: sum(c[k] for c in counts) for k in ('bursts', 'alarms', 'predicted', 'tp_alarms')}
    div = lambda a, b: a / b if b else None
    in_alarms = sum(c['alarms_in_time'][0] for c in counts)
    in_bursts = sum(c['bursts_in_time'][0] for c in counts)
    p, r = div(tot['tp_alarms'], tot['alarms']), div(tot['predicted'], tot['bursts'])
    lp, lr = div(in_alarms, tot['alarms']), div(in_bursts, tot['bursts'])
    ms = lambda key: stats([x * unit_ms for c in counts for x in c[key]])
    return dict(tot, precision=p, recall=r, f1=_f1(p, r),
                lag_precision=lp, lag_recall=lr, lag_f1=_f1(lp, lr),
                bursts_in_time=in_bursts, in_time_share=div(in_bursts, tot['predicted']),
                lead_ms=ms('lead'), lead_after_lag_ms=ms('lead_after_lag'))


def first_alarm_leads(alarm, onsets, qtime_samples, h):
    """Per predicted onset o: (o, first alarm a in [o-h, o), o-a, qtime[a], o-a-qtime[a]).
    Sample units; the lag of a probe is its own queueing delay at s1."""
    at = np.flatnonzero(alarm)
    qt = np.asarray(qtime_samples, dtype=float)[at]
    onsets = np.asarray(onsets, dtype=int)
    c = lag_score(at, qt, onsets, h)
    hit = [o for o in onsets if np.any((at >= o - h) & (at < o))]
    return [(int(o), int(at[j]), int(o - at[j]), float(qt[j]), x)
            for o, j, x in zip(hit, c['first_alarm'], c['lead_after_lag'])]


def lag_counts(alarm, onsets, qtime_samples, h, required=(0, 2, 5, 10)):
    """lag_score() for a boolean alarm series in sample units (in-burst samples
    already cleared), with a probe's queueing delay at s1 as its lag: an upper
    bound, the path after s1 is ignored (Milestones 2 and 3).
    bursts_in_time[L]: bursts whose first alarm leaves a lead after lag of L.
    alarms_in_time[L]: alarms followed by an onset within h that their own
    report precedes by L."""
    at = np.flatnonzero(np.asarray(alarm, dtype=bool))
    c = lag_score(at, np.asarray(qtime_samples, dtype=float)[at], np.asarray(onsets, dtype=int),
                  h, required)
    return dict(c, index_lead=[int(x) for x in c['lead']])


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
