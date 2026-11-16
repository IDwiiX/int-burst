#!/usr/bin/env python3
# Milestone 3, exploratory recheck (asked after Milestone 4; NOT part of the
# Milestone 3 protocol, and it changes none of its recorded results).
#   .venv/bin/python analysis/ml/deadline_check.py            # data/m3-deadline.json
# Milestone 3 called a warning "in time" if the alarm's report left s1 before
# the first probe that reports the burst (the onset probe) was SENT. But that
# probe reads the queue when it leaves it, about one queue wait later: the
# queue reaches Q at the onset probe's EGRESS. Here the deadline is that egress
# time, and the alarm is in hand when its probe reaches the collector:
#     in time  <=>  ktime(alarm probe) < egress_ts(onset probe) + offset
# Alarms, bursts and the h-window (in samples, by send index) are Milestone 3's.
# The queue is only seen when a probe leaves, so it reached Q somewhere between
# the egress of the probe before the onset probe (still below Q) and the onset
# probe's. The first is given too ('strict'): the earliest the deadline can be.
# An alarm raised on a probe that never arrived is taken as in hand when the
# next probe arrives.
#
# offset = collector clock - s1's clock. v1 recordings carry no send time, so:
#   upper bound  min(ktime - egress_ts): exact if the fastest probe took no
#                time from s1's egress to the sink. Deadlines are latest here.
#   lower bound  max(nominal send time - egress_ts), with the nominal send
#                time t_start_mono_ns + seq x period from the .sent file. Valid
#                because the sender never sends a probe before its slot
#                (traffic/send_probes.py) and a probe leaves s1 after it was
#                sent. Deadlines are earliest here. (egress_ts - qtime, the
#                enqueue time, would be a little tighter, but one probe of
#                ds006 carries a qtime longer than its stay can have been.)
# The offset is taken as constant over a run, except where s1's clock steps
# against the collector's (clock_step): then each part has its own bounds and a
# deadline uses those of the onset probe's part. One run has such a step: in
# ds040, s1's clock falls 672 ms behind between probes 37495 and 37496.
#
# Training runs: out-of-fold scores of the cross-validation (build/ml/cv_*.pkl)
# with the frozen thresholds. Test runs: the frozen models were not saved, so
# they are fitted again exactly as evaluate_test.py does (same configuration,
# same data, nothing chosen); the script checks that the old in-time shares it
# gets equal the recorded ones.
import argparse
import json
import os
import pickle
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, '..'))
sys.path.insert(0, os.path.join(HERE, '..', 'm4'))

OUT = 'data/m3-deadline.json'
BOUNDS = ('lo', 'hi')


def offset_bounds_v1(kt_ns, eg_us, seq, t0_ns, period_ns, received):
    """(lo, hi) in ns for offset = collector clock - s1's clock, from the
    received probes of a v1 recording."""
    r = np.asarray(received, dtype=bool)
    kt, eg = np.asarray(kt_ns, dtype=np.int64)[r], np.asarray(eg_us, dtype=np.int64)[r]
    nominal = int(t0_ns) + np.asarray(seq, dtype=np.int64)[r] * int(period_ns)
    return int((nominal - 1000 * eg).max()), int((kt - 1000 * eg).min())


def clock_step(kt_ns, eg_us, limit_ms=5.0, min_part=1000):
    """Index of the first probe after a lasting step of collector clock - s1's
    clock, or None. kt and eg of the received probes, in send order. A stall
    delays reports for a while but the fastest ones before and after it take the
    same time; after a step they do not."""
    b = np.asarray(kt_ns, dtype=np.int64) - 1000 * np.asarray(eg_us, dtype=np.int64)
    if len(b) < 2 * min_part:
        return None
    pre, suf = np.minimum.accumulate(b), np.minimum.accumulate(b[::-1])[::-1]
    d = (suf[1:] - pre[:-1]) / 1e6                         # fastest after i - fastest up to i
    up, down = np.flatnonzero(d > limit_ms), np.flatnonzero(d < -limit_ms)
    i = int(up[0]) + 1 if len(up) else int(down[-1]) + 1 if len(down) else None
    return i if i is not None and min_part <= i <= len(b) - min_part else None


def deadline_counts(alarm, onsets, kt_ns, eg_us, received, off_ns, h, strict=False):
    """Milestone 3's alarms and bursts (sample index, in-burst alarms already
    cleared) against the deadline 'the onset probe leaves s1'; strict: 'the
    last received probe before it leaves s1'. off_ns: one offset, or one per sample."""
    received = np.asarray(received, dtype=bool)
    n = len(received)
    off_ns = np.broadcast_to(np.asarray(off_ns, dtype=np.int64), (n,))
    # For every sample: the first received probe at or after it.
    nxt = np.where(received, np.arange(n), n)
    nxt = np.minimum.accumulate(nxt[::-1])[::-1]
    kt, eg = np.asarray(kt_ns, dtype=np.int64), np.asarray(eg_us, dtype=np.int64)
    hand = lambda i: kt[nxt[i]]
    at = np.flatnonzero(np.asarray(alarm, dtype=bool))
    at = at[nxt[at] < n]
    onsets = np.asarray(onsets, dtype=int)
    at_dl = nxt
    if strict:                                             # for every sample: the last received probe before it
        prv = np.maximum.accumulate(np.where(received, np.arange(n), -1))
        at_dl = np.concatenate(([n], np.where(prv[:-1] >= 0, prv[:-1], n)))
    deadline = {int(o): 1000 * eg[at_dl[o]] + off_ns[at_dl[o]] for o in onsets if at_dl[o] < n}
    k = np.searchsorted(onsets, at, side='right')                 # next onset after each alarm
    tp = tp_in = 0
    for a, j in zip(at, k):
        if j < len(onsets) and onsets[j] - a <= h and int(onsets[j]) in deadline:
            tp += 1
            tp_in += bool(hand(a) < deadline[int(onsets[j])])
    lead, lost = [], 0
    for o in onsets:
        j = int(np.searchsorted(at, o - h, side='left'))
        if j < len(at) and at[j] < o and int(o) in deadline:
            lead.append((deadline[int(o)] - hand(at[j])) / 1e6)
            lost += not received[at[j]]
    return {'bursts': len(onsets), 'alarms': len(at), 'tp_alarms': tp, 'tp_in_time': tp_in,
            'predicted': len(lead), 'in_time': int(np.sum(np.asarray(lead) > 0)), 'lead_ms': lead,
            'alarm_on_lost_probe': lost}


def pooled(counts):
    s = lambda k: sum(c[k] for c in counts)
    lead = np.array([x for c in counts for x in c['lead_ms']])
    p = s('tp_in_time') / s('alarms') if s('alarms') else None
    r = s('in_time') / s('bursts') if s('bursts') else None
    return {'in_time_share_predicted': s('in_time') / s('predicted') if s('predicted') else None,
            'lag_precision': p, 'lag_recall': r,
            'lag_f1': None if p is None or r is None else (0.0 if p + r == 0 else 2 * p * r / (p + r)),
            'lead_ms_median': float(np.median(lead)) if len(lead) else None,
            'lead_ms_p10': float(np.percentile(lead, 10)) if len(lead) else None,
            'predicted': s('predicted'), 'bursts': s('bursts'), 'alarm_on_lost_probe': s('alarm_on_lost_probe')}


def clocks(run):
    """ktime, s1 egress (unwrapped) and the offset bounds (per sample) of a loaded run."""
    from check_csv import read_kv
    from truth import unwrap_u32
    import pandas as pd
    df = pd.read_csv(run['name'] + '.csv')
    g = df[df['hop_index'] == 0].sort_values('probe_seq').drop_duplicates('probe_seq')
    seq = g['probe_seq'].to_numpy(dtype=np.int64)
    first, n = int(seq.min()), len(run['q'])
    assert n == int(seq.max()) - first + 1
    recv = np.zeros(n, dtype=bool)
    recv[seq - first] = True
    kt, eg = np.zeros(n, dtype=np.int64), np.zeros(n, dtype=np.int64)
    kt[seq - first] = g['ktime_ns'].to_numpy(dtype=np.int64)
    eg[seq - first] = unwrap_u32(g['egress_ts_us'])
    sent = read_kv(run['name'] + '.sent')
    period_ns = int(round(1e9 / float(sent['rate_target'])))
    step = clock_step(kt[recv], eg[recv])
    cut = n if step is None else int(np.flatnonzero(recv)[step])
    off = {b: np.zeros(n, dtype=np.int64) for b in BOUNDS}
    for part in (slice(0, cut), slice(cut, n)):
        if part.start < part.stop:
            lo, hi = offset_bounds_v1(kt[part], eg[part], first + np.arange(n)[part], int(sent['t_start_mono_ns']),
                                      period_ns, recv[part])
            off['lo'][part], off['hi'][part] = lo, hi
    return {'kt': kt, 'eg': eg, 'recv': recv, 'off': off, 'clock_step_at': None if step is None else first + cut}


def evaluate(runs, alarms, h):
    """Old (Milestone 3) and new numbers for one predictor at one h."""
    import metrics as M
    from telemetry_lag import lag_counts, lag_summary
    old = M.evaluate(runs, alarms, h)
    lcs = []
    new = {b: [] for b in BOUNDS + ('strict',)}
    for r, al in zip(runs, alarms):
        al = np.asarray(al, dtype=bool) & ~r['in_burst']
        lcs.append(lag_counts(al, r['onsets'], r['qt'], h, (0,)))
        for b in BOUNDS:
            new[b].append(deadline_counts(al, r['onsets'], r['kt'], r['eg'], r['recv'], r['off'][b], h))
        new['strict'].append(deadline_counts(al, r['onsets'], r['kt'], r['eg'], r['recv'], r['off']['lo'], h, strict=True))
    a, bt, tin = (sum(c[k] for c in lcs) for k in ('alarms', 'bursts', 'predicted'))
    p = sum(c['alarms_in_time'][0] for c in lcs) / a if a else None
    rc = sum(c['bursts_in_time'][0] for c in lcs) / bt if bt else None
    return {'old': {'in_time_share_predicted': old['in_time_share_predicted'],
                    'lag_precision': p, 'lag_recall': rc,
                    'lag_f1': None if p is None or rc is None else (0.0 if p + rc == 0 else 2 * p * rc / (p + rc)),
                    'lead_after_lag_median_samples': old['lead_after_lag_median'],
                    'f1_send_index': old['f1'], 'lead_median_samples': old['lead_median_samples']},
            'new': {b: pooled(v) for b, v in new.items()}}


def frozen_scores(parts, names, frozen):
    """(training runs, test runs or None, scores) for Milestone 3's frozen
    models. scores[part, model, h]: one array per run. Training runs: the
    out-of-fold scores of the cross-validation. Test runs: each model fitted
    again on all training runs exactly as evaluate_test.py does."""
    import models
    from cv import windows
    from features import HORIZONS, load_part, stack, unstack
    train = load_part('train')
    scores = {}                                            # (part, model, h) -> one array per run
    if 'train' in parts:
        for name in names:
            with open('build/ml/cv_%s.pkl' % name, 'rb') as fh:
                oof = pickle.load(fh)['oof']
            for h in HORIZONS:
                scores['train', name, h] = unstack(train, oof[h])
    test = None
    if 'test' in parts:
        Xtr, _, ytr = stack(train)
        wtr = windows(train) if 'gru' in names else None
        test = load_part('test')
        Xte, _, _ = stack(test)
        wte = windows(test) if 'gru' in names else None
        for name in names:
            t = time.time()
            if name == 'gru':
                import gru
                net, _, _ = gru.fit(wtr, np.column_stack([ytr[h] for h in HORIZONS]), np.arange(len(Xtr)),
                                    frozen['models']['gru'][str(HORIZONS[0])])
                p = gru.predict(net, wte, np.arange(len(Xte)))
                for j, h in enumerate(HORIZONS):
                    scores['test', name, h] = unstack(test, p[:, j])
            else:
                for h in HORIZONS:
                    cfg = frozen['models'][name][str(h)]
                    scores['test', name, h] = unstack(test, models.predict(name, models.fit(name, Xtr, ytr[h], cfg), Xte))
            log('%s fitted as in evaluate_test.py, %.0f s' % (name, time.time() - t))
        del Xtr, Xte
    return train, test, scores


def log(msg):
    print('[%s] %s' % (time.strftime('%H:%M:%S'), msg), file=sys.stderr, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--parts', default='train,test')
    ap.add_argument('--no-gru', action='store_true')
    a = ap.parse_args()
    import metrics as M
    from cv import LABEL
    from features import HORIZONS
    with open(os.path.join(HERE, 'frozen.json')) as f:
        frozen = json.load(f)
    names = [m for m in frozen['models'] if not (a.no_gru and m == 'gru')]
    out = {'exploratory': True, 'note': 'not part of the Milestone 3 protocol; recorded results unchanged', 'parts': {}}

    train, test, scores = frozen_scores(a.parts, names, frozen)

    recorded = {'train': 'data/m3-cv.json', 'test': 'data/m3-test.json'}
    for part, runs in (('train', train), ('test', test)):
        if part not in a.parts:
            continue
        for r in runs:
            r.pop('X', None)
            r.update(clocks(r))
        with open(recorded[part]) as f:
            rec = {(x['model'], x['h']): x['in_time_share_predicted']
                   for x in json.load(f)['rows'] if x.get('subset', 'all') == 'all'}
        gaps = [float((r['off']['hi'] - r['off']['lo']).max()) / 1e6 for r in runs]
        assert min(float((r['off']['hi'] - r['off']['lo']).min()) for r in runs) >= 0, 'offset bounds cross in a run'
        steps = {r['name']: r['clock_step_at'] for r in runs if r['clock_step_at'] is not None}
        rows = []
        for h in HORIZONS:
            for model in list(M.BASELINES) + names:
                if model in M.BASELINES:
                    alarms = [M.baseline_alarms(r, h)[model] for r in runs]
                else:
                    thr = frozen['models'][model][str(h)]['threshold']
                    alarms = [np.nan_to_num(s, nan=-np.inf) >= thr for s in scores[part, model, h]]
                e = evaluate(runs, alarms, h)
                got, want = e['old']['in_time_share_predicted'], rec.get((model, h))
                e.update(model=model, h=h, recorded_in_time_share=want,
                         reproduces_recorded=bool(want is not None and got is not None and abs(got - want) < 5e-4))
                rows.append(e)
        out['parts'][part] = {'runs': len(runs), 'bursts': sum(len(r['onsets']) for r in runs),
                              'offset_bounds_apart_ms': {'min': min(gaps), 'median': float(np.median(gaps)), 'max': max(gaps)},
                              'clock_step_at_probe': steps,
                              'rows': rows}
        f = lambda v, p='%.3f': '  -  ' if v is None else p % v
        print('\n%s runs (%d runs, %d bursts); offset bounds %.2f ms apart (median, max %.2f); clock steps: %s' % (
            part, len(runs), out['parts'][part]['bursts'], float(np.median(gaps)), max(gaps), steps or 'none'))
        print('in = in-time share of the predicted bursts; F1 = lag-adjusted; lead = median, old in samples, new in ms')
        print('%-10s %3s | %7s %6s %8s | %7s %7s %7s %6s %6s %8s | %s' % (
            'predictor', 'h', 'old in', 'old F1', 'old lead', 'strict', 'new lo', 'new hi', 'F1 lo', 'F1 hi', 'lead lo',
            'F1 by send index'))
        for e in rows:
            print('%-10s %3d | %7s %6s %8s | %7s %7s %7s %6s %6s %8s | %s%s' % (
                LABEL[e['model']], e['h'], f(e['old']['in_time_share_predicted']), f(e['old']['lag_f1']),
                f(e['old']['lead_after_lag_median_samples'], '%.1f'),
                f(e['new']['strict']['in_time_share_predicted']), f(e['new']['lo']['in_time_share_predicted']), f(e['new']['hi']['in_time_share_predicted']),
                f(e['new']['lo']['lag_f1']), f(e['new']['hi']['lag_f1']), f(e['new']['lo']['lead_ms_median'], '%.1f'),
                f(e['old']['f1_send_index']), '' if e['reproduces_recorded'] else '   (old share differs from the recorded %s)'
                % f(e['recorded_in_time_share'])))
    with open(OUT, 'w') as fh:
        json.dump(out, fh, indent=1)
    log('wrote %s' % OUT)


if __name__ == '__main__':
    main()
