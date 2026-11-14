#!/usr/bin/env python3
# Milestone 3 evaluation: every predictor (baseline or model) becomes a boolean
# alarm series per run and goes through the same scorer, analyze.score, and the
# same lag accounting, telemetry_lag.lag_counts. Counts are pooled over runs.
#
# Stall-free scoring (as recall_no_stall in analyze.py, extended to precision):
# bursts with a stall in [onset-h, onset) are removed, and so are the alarms in
# that window, which would otherwise turn into false alarms.
import os
import sys

import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_curve

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from analyze import ewma_alarms, pool, score, stall_before, threshold_alarms  # noqa: E402
from telemetry_lag import lag_counts, lag_summary  # noqa: E402

from features import Q, horizon_target  # noqa: E402

THR, ALPHA = 10.0, 0.2                  # the Milestone 2 baselines, never tuned here
REQUIRED = (0, 2, 5, 10)                # required lead after lag, samples
BASELINES = ('threshold', 'ewma_slope')


def baseline_alarms(run, h):
    return {'threshold': threshold_alarms(run['q'], THR),
            'ewma_slope': ewma_alarms(run['q'], Q, h, ALPHA)}


def evaluate(runs, alarms, h, stall_free=False, keep_leads=False):
    """Pooled metrics for one predictor at horizon h. alarms: one boolean array
    per run; in-burst samples are ignored."""
    scs, lcs, minutes = [], [], 0.0
    for r, al in zip(runs, alarms):
        al = np.asarray(al, dtype=bool) & ~r['in_burst']
        onsets = r['onsets']
        if stall_free:
            sb = stall_before(onsets, r['stall'], h)
            for o in onsets[sb]:
                al[max(0, o - h):o] = False
            onsets = onsets[~sb]
        scs.append(score(al, r['in_burst'], onsets, h, r['period_ms']))
        lcs.append(lag_counts(al, onsets, r['qt'], h, REQUIRED))
        minutes += len(al) * r['period_ms'] / 60000.0
    p, lag = pool(scs), lag_summary(lcs)
    index = [x for c in lcs for x in c['index_lead']]
    after = lag['lead_after_lag_samples']
    res = {k: p[k] for k in ('alarms', 'tp_alarms', 'bursts', 'bursts_predicted',
                             'precision', 'recall', 'f1')}
    res.update(
        alarms_per_min=p['alarms'] / minutes,
        lead_mean_samples=float(np.mean(index)) if index else None,
        lead_median_samples=float(np.median(index)) if index else None,
        lead_mean_ms=p['mean_lead_ms'],
        in_time_share_predicted=lag['share_predicted_in_time'],
        in_time_share_bursts=lag['share_bursts_in_time'],
        lead_after_lag_median=after.get('median'), lead_after_lag_p10=after.get('p10'),
        lead_after_lag_p90=after.get('p90'),
        by_required_lead=lag['by_required_lead'])
    if keep_leads:
        res['lead_after_lag'] = [round(x, 3) for c in lcs for x in c['lead_after_lag']]
    return res


def _pooled(runs, scores, h):
    y = np.concatenate([horizon_target(r['onsets'], len(r['q']), h)[~r['in_burst']] for r in runs])
    s = np.concatenate([np.asarray(s)[~r['in_burst']] for r, s in zip(runs, scores)])
    return y, s


def sample_pr_auc(runs, scores, h):
    """Average precision of the per-sample target over out-of-burst samples."""
    return float(average_precision_score(*_pooled(runs, scores, h)))


def pr_curve(runs, scores, h, points=200):
    """Sample-level PR curve, thinned to about `points` points evenly spaced in
    recall. (data/m3-test.json was written with an earlier version that spaced
    them evenly over thresholds, which is coarse at low recall.)"""
    p, r, _ = precision_recall_curve(*_pooled(runs, scores, h))
    # r decreases from 1 to 0 along the arrays.
    i = np.unique(np.searchsorted(-r, -np.linspace(1, 0, points)).clip(0, len(r) - 1))
    return {'precision': [round(float(x), 5) for x in p[i]],
            'recall': [round(float(x), 5) for x in r[i]]}


def threshold_candidates(runs, scores, n=120):
    """Score levels that make 0.01% to 30% of the out-of-burst samples alarm."""
    s = np.concatenate([np.asarray(s)[~r['in_burst']] for r, s in zip(runs, scores)])
    return np.unique(np.quantile(s, 1 - np.geomspace(1e-4, 0.3, n)))


def choose_threshold(runs, scores, h, candidates=None):
    """Alarm threshold (score >= thr) with the best pooled event-based F1.
    Returns (thr, f1, [(thr, f1), ...]); ties go to the lower threshold."""
    if candidates is None:
        candidates = threshold_candidates(runs, scores)
    curve = []
    for c in sorted(candidates):
        f1 = pool([score(np.nan_to_num(np.asarray(s, dtype=float), nan=-np.inf) >= c,
                         r['in_burst'], r['onsets'], h, r['period_ms'])
                   for r, s in zip(runs, scores)])['f1']
        curve.append((float(c), -1.0 if f1 is None else f1))
    thr, f1 = max(curve, key=lambda x: x[1])
    return thr, f1, curve
