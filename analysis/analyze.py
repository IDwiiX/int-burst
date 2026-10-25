#!/usr/bin/env python3
# Offline burst labelling and two non-ML baselines.
#   .venv/bin/python analysis/analyze.py data/r1.csv --Q 20 --k 5 --h 10 [--merge 50] [--sched data/r1.sched]
#
# Time axis: one sample per probe (probe_seq). Missing probes are filled with
# the previous value so "h samples ahead" always means h probe periods.
# Burst: a run of qdepth >= Q lasting at least k samples; onset = first sample.
# Bursts separated by fewer than `merge` samples are joined into one, so a queue
# hovering around Q does not count as several bursts. The dip counts as in-burst.
# Alarms are only counted outside bursts. An alarm at t is a true positive if
# some onset falls in (t, t+h]. A burst counts as predicted if an alarm falls
# in [onset-h, onset-1]; lead time = onset - first such alarm.
import argparse
import json
import os

import numpy as np
import pandas as pd


def label_bursts(q, Q, k, merge=0):
    above = np.concatenate(([False], q >= Q, [False]))
    d = np.diff(above.astype(np.int8))
    starts, ends = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
    keep = (ends - starts) >= k
    starts, ends = starts[keep], ends[keep]
    if merge > 0 and len(starts) > 1:
        new = np.concatenate(([True], starts[1:] - ends[:-1] >= merge))
        starts, ends = starts[new], np.append(ends[np.flatnonzero(new)[1:] - 1], ends[-1])
    in_burst = np.zeros(len(q), dtype=bool)
    for s, e in zip(starts, ends):
        in_burst[s:e] = True
    return in_burst, starts, ends


def threshold_alarms(q, thr):
    return q >= thr


def ewma_alarms(q, Q, h, alpha):
    e = np.empty(len(q))
    e[0] = q[0]
    for t in range(1, len(q)):
        e[t] = alpha * q[t] + (1 - alpha) * e[t - 1]
    s = np.diff(e, prepend=e[0])
    return (e + h * s >= Q) & (s > 0)


def score(alarm, in_burst, onsets, h, dt_ms):
    alarm = alarm & ~in_burst
    at = np.flatnonzero(alarm)
    # Next onset strictly after each alarm.
    nxt = np.searchsorted(onsets, at, side='right')
    valid = nxt < len(onsets)
    tp = int(np.sum(onsets[nxt[valid]] - at[valid] <= h))
    leads = []
    for o in onsets:
        w = at[(at >= o - h) & (at < o)]
        if len(w):
            leads.append(int(o - w[0]))
    precision = tp / len(at) if len(at) else None
    recall = len(leads) / len(onsets) if len(onsets) else None
    if precision is None or recall is None:
        f1 = None
    elif precision + recall == 0:
        f1 = 0.0
    else:
        f1 = 2 * precision * recall / (precision + recall)
    lead = float(np.mean(leads)) if leads else None
    return {
        'alarms': len(at), 'tp_alarms': tp, 'bursts': len(onsets), 'bursts_predicted': len(leads),
        'precision': precision, 'recall': recall, 'f1': f1,
        'mean_lead_samples': lead, 'mean_lead_ms': lead * dt_ms if lead is not None else None,
    }


def load_series(df, hop):
    g = df[df['hop_index'] == hop].sort_values('probe_seq').drop_duplicates('probe_seq')
    full = np.arange(g['probe_seq'].min(), g['probe_seq'].max() + 1)
    s = g.set_index('probe_seq').reindex(full)
    filled = int(s['qdepth'].isna().sum())
    s = s.ffill()
    return s, filled


def plot(df, series, hop, in_burst, sched, Q, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    t0 = df['ktime_ns'].min()
    hops = sorted(df['hop_index'].unique())
    fig, axes = plt.subplots(len(hops), 1, sharex=True, figsize=(10, 2.4 * len(hops)), squeeze=False)
    for ax, hi in zip(axes[:, 0], hops):
        g = df[df['hop_index'] == hi].sort_values('ktime_ns')
        t = (g['ktime_ns'] - t0) / 1e9
        if sched is not None:
            ts, st = sched['t_mono_ns'].to_numpy(), sched['state'].to_numpy()
            for i in range(len(ts) - 1):
                if st[i] == 1:
                    ax.axvspan((ts[i] - t0) / 1e9, (ts[i + 1] - t0) / 1e9, color='#d9d9d9', lw=0)
        if hi == hop:
            bt = (series['ktime_ns'].to_numpy() - t0) / 1e9
            ax.fill_between(bt, 0, 1, where=in_burst, transform=ax.get_xaxis_transform(),
                            color='#f2c6a0', lw=0, step='post')
            ax.axhline(Q, color='#7f7f7f', lw=1, ls='--')
        ax.plot(t, g['qdepth'], color='#2a6fb0', lw=1)
        ax.set_ylim(0, max(1, g['qdepth'].max()) * 1.05)
        ax.set_ylabel('s%d qdepth (pkts)' % g['swid'].iloc[0])
        ax.grid(axis='y', color='#e6e6e6', lw=0.8)
        ax.spines[['top', 'right']].set_visible(False)
    axes[-1, 0].set_xlabel('time since first probe (s)')
    title = 'Per-hop queue depth. Orange: labelled burst (hop %d, Q=%d)' % (hop, Q)
    if sched is not None:
        title += ', gray: iperf3 on'
    axes[0, 0].set_title(title, loc='left', fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('csv')
    ap.add_argument('--Q', type=int, required=True, help='burst threshold, packets')
    ap.add_argument('--k', type=int, required=True, help='minimum burst length, samples')
    ap.add_argument('--h', type=int, required=True, help='prediction horizon, samples')
    ap.add_argument('--merge', type=int, default=50,
                    help='join bursts less than this many samples apart (0 = off)')
    ap.add_argument('--thr', type=float, help='threshold baseline level (default Q/2)')
    ap.add_argument('--alpha', type=float, default=0.2, help='EWMA weight')
    ap.add_argument('--hop', type=int, default=0, help='hop_index to analyse (0 = s1)')
    ap.add_argument('--sched', help='burst schedule CSV, only used for the plot')
    ap.add_argument('--out', help='output prefix (default: csv path without .csv)')
    a = ap.parse_args()

    out = a.out or os.path.splitext(a.csv)[0]
    thr = a.thr if a.thr is not None else a.Q / 2
    df = pd.read_csv(a.csv)
    series, filled = load_series(df, a.hop)
    q = series['qdepth'].to_numpy()
    dt_ms = float(np.median(np.diff(series['ktime_ns'].to_numpy()))) / 1e6

    in_burst, onsets, ends = label_bursts(q, a.Q, a.k, a.merge)
    res = {
        'csv': a.csv, 'hop_index': a.hop, 'swid': int(series['swid'].iloc[0]),
        'Q': a.Q, 'k': a.k, 'merge': a.merge, 'h': a.h, 'thr': thr, 'alpha': a.alpha,
        'samples': len(q), 'filled_samples': filled, 'median_dt_ms': dt_ms,
        'bursts': len(onsets), 'burst_samples_frac': float(in_burst.mean()),
        'mean_burst_len_samples': float(np.mean(ends - onsets)) if len(onsets) else None,
        'threshold': score(threshold_alarms(q, thr), in_burst, onsets, a.h, dt_ms),
        'ewma_slope': score(ewma_alarms(q, a.Q, a.h, a.alpha), in_burst, onsets, a.h, dt_ms),
    }

    sched = pd.read_csv(a.sched) if a.sched else None
    plot(df, series, a.hop, in_burst, sched, a.Q, out + '.qdepth.png')
    with open(out + '.results.json', 'w') as f:
        json.dump(res, f, indent=2)

    print('swid %d: %d samples (%d filled), dt %.3f ms, %d bursts (Q=%d, k=%d, merge=%d), %.1f%% in burst'
          % (res['swid'], res['samples'], filled, dt_ms, res['bursts'], a.Q, a.k, a.merge,
             100 * res['burst_samples_frac']))
    fmt = lambda v, p='%.3f': '-' if v is None else p % v
    print('%-11s %7s %7s %7s %7s %7s %10s %9s' %
          ('baseline', 'alarms', 'bursts', 'prec', 'recall', 'f1', 'lead_smp', 'lead_ms'))
    for name in ('threshold', 'ewma_slope'):
        r = res[name]
        print('%-11s %7d %7d %7s %7s %7s %10s %9s' % (
            name, r['alarms'], r['bursts'], fmt(r['precision']), fmt(r['recall']), fmt(r['f1']),
            fmt(r['mean_lead_samples'], '%.2f'), fmt(r['mean_lead_ms'], '%.2f')))
    print('wrote %s.results.json and %s.qdepth.png' % (out, out))


if __name__ == '__main__':
    main()
