#!/usr/bin/env python3
# Offline burst labelling, stall flags and two non-ML baselines.
#   .venv/bin/python analysis/analyze.py data/r1.csv --Q 20 --k 5 --h 10 [--merge 50] [--sched data/r1.sched] [--samples]
#   .venv/bin/python analysis/analyze.py --split data/split.json --part test --Q 20 --k 5 --h-sweep --out data/test
# --h, --k and --merge are in samples (probe periods), not ms.
#
# Time axis: one sample per probe (probe_seq). Missing probes are filled with
# the previous value so "h samples ahead" always means h probe periods.
# Burst: a run of qdepth >= Q lasting at least k samples; onset = first sample.
# Bursts separated by fewer than `merge` samples are joined into one, so a queue
# hovering around Q does not count as several bursts. The dip counts as in-burst.
# Alarms are only counted outside bursts. An alarm at t is a true positive if
# some onset falls in (t, t+h]. A burst counts as predicted if an alarm falls
# in [onset-h, onset-1]; lead time = onset - first such alarm.
#
# Stall: the arrival gap between consecutive probes received at h2 (ktime_ns, in
# seq order; the path is FIFO) exceeds the expected spacing, (missing seqs + 1)
# probe periods, by --stall-ms (4) or more. Dropped probes are thus not stalls;
# at 1 kHz with nothing lost this is the M1 rule "gap >= 5 ms". The probe that
# ends the gap and any missing probes inside it are flagged. A burst is "after a
# stall" if a flagged sample falls in [onset-h, onset).
# Correction (2026-11-16): --stall-after W (default 64, the queue's depth) also
# flags the probes lost behind a gap: the first run of missing probes starting
# within W samples after the probe that ends the gap, up to as many as were sent
# during the gap. A halted switch drops the probes sent while it is halted, but
# they are missing after the probes it had already queued, not inside the gap
# (ds040: a 675 ms gap, then 46 queued probes, then 331 missing ones).
# --stall-after 0 is the rule as first written. analysis/ml loads runs without
# this option and keeps that rule.
#
# --h-sweep [2,5,10,25,50]: h in samples. Each row also gives h in ms, using the
# nominal probe period (1000 / rate_target from <run>.sent, or --period-ms); that
# is empty if the runs have different periods. Counts are pooled over all runs
# given; the lead is the mean over all predicted bursts. Writes
# <out>.hsweep.{json,csv,png}.
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from check_csv import read_kv  # noqa: E402

H_SWEEP_DEFAULT = '2,5,10,25,50'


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


def holt(q, alpha, beta):
    """Holt's linear method: level and trend per sample, starting at level
    q[0], trend 0. An EWMA lags a steady ramp by (1 - alpha) / alpha samples
    (4 at alpha = 0.2); the trend term removes that lag."""
    x = np.asarray(q, dtype=float).tolist()         # plain floats: the loop is ~10x faster
    lv, tr = x[0], 0.0
    level, trend = [lv], [tr]
    for v in x[1:]:
        nxt = alpha * v + (1 - alpha) * (lv + tr)
        tr = beta * (nxt - lv) + (1 - beta) * tr
        lv = nxt
        level.append(lv)
        trend.append(tr)
    return np.array(level), np.array(trend)


def holt_alarms(q, Q, h, alpha, beta):
    level, trend = holt(q, alpha, beta)
    return (level + h * trend >= Q) & (trend > 0)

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


def flag_stalls(ktime_ns, filled, period_ms, thr_ms=4.0, after_gap=0):
    """Arrival gap (ms, NaN on filled samples and the first one) and a stall mask:
    the received probe ending a gap that exceeds (missing + 1) * period_ms by
    >= thr_ms, plus the filled samples inside it.
    after_gap = W > 0 (correction of 2026-11-16) also flags the probes lost
    behind the gap: the first run of filled samples that starts within W samples
    after the probe ending the gap, up to ceil(excess / period_ms) of them, the
    number of probes sent during the halt. W is the queue's depth: the probes
    queued when the halt began still come out first."""
    kt = np.asarray(ktime_ns).astype(np.int64)
    filled = np.asarray(filled, dtype=bool)
    gap = np.full(len(kt), np.nan)
    stall = np.zeros(len(kt), dtype=bool)
    idx = np.flatnonzero(~filled)
    if len(idx) < 2:
        return gap, stall
    g = np.diff(kt[idx]) / 1e6
    gap[idx[1:]] = g
    excess = g - np.diff(idx) * period_ms
    n = len(kt)
    for j in np.flatnonzero(excess >= thr_ms - 1e-9):
        end = idx[j + 1]
        stall[idx[j] + 1:end + 1] = True
        if after_gap > 0:
            lost = np.flatnonzero(filled[end + 1:end + 1 + after_gap])
            if len(lost):
                a = end + 1 + int(lost[0])
                b, limit = a, a + int(np.ceil(excess[j] / period_ms - 1e-9))
                while b < n and b < limit and filled[b]:
                    b += 1
                stall[a:b] = True
    return gap, stall


def stall_before(onsets, stall, h):
    """Per onset: any stall sample in [onset-h, onset)."""
    return np.array([bool(stall[max(0, o - h):o].any()) for o in onsets], dtype=bool)


def pool(results):
    """Sum score() counts over runs; lead = mean over all predicted bursts."""
    s = {k: sum(r[k] for r in results) for k in ('alarms', 'tp_alarms', 'bursts', 'bursts_predicted')}
    p = s['tp_alarms'] / s['alarms'] if s['alarms'] else None
    r = s['bursts_predicted'] / s['bursts'] if s['bursts'] else None
    f1 = None if p is None or r is None else (0.0 if p + r == 0 else 2 * p * r / (p + r))
    lead = (sum(x['mean_lead_ms'] * x['bursts_predicted'] for x in results
                if x['mean_lead_ms'] is not None) / s['bursts_predicted']
            if s['bursts_predicted'] else None)
    return dict(s, precision=p, recall=r, f1=f1, mean_lead_ms=lead)


def _span(vals):
    v = [x for x in vals if x is not None]
    return (min(v), max(v)) if v else (None, None)


def sweep_h(runs, h_list, Q, thr, alpha):
    """runs: dicts with q, in_burst, onsets, stall, period_ms. h in samples.
    One row per (h, baseline); h_ms is None when the runs' periods differ."""
    periods = {r['period_ms'] for r in runs}
    period = periods.pop() if len(periods) == 1 else None
    rows = []
    for h in h_list:
        h = int(h)
        per = {'threshold': [], 'ewma_slope': []}
        clean = {'threshold': [], 'ewma_slope': []}
        n_stall = 0
        for r in runs:
            sb = stall_before(r['onsets'], r['stall'], h)
            n_stall += int(sb.sum())
            alarms = {'threshold': threshold_alarms(r['q'], thr),
                      'ewma_slope': ewma_alarms(r['q'], Q, h, alpha)}
            for name, al in alarms.items():
                per[name].append(score(al, r['in_burst'], r['onsets'], h, r['period_ms']))
                clean[name].append(score(al, r['in_burst'], r['onsets'][~sb], h, r['period_ms']))
        for name in per:
            p = pool(per[name])
            pmin, pmax = _span([x['precision'] for x in per[name]])
            rmin, rmax = _span([x['recall'] for x in per[name]])
            rows.append(dict(p, h_samples=h, h_ms=None if period is None else h * period,
                             baseline=name,
                             precision_min=pmin, precision_max=pmax,
                             recall_min=rmin, recall_max=rmax,
                             bursts_stall_before=n_stall,
                             recall_no_stall=pool(clean[name])['recall']))
    return rows


def load_series(df, hop):
    g = df[df['hop_index'] == hop].sort_values('probe_seq').drop_duplicates('probe_seq')
    full = np.arange(g['probe_seq'].min(), g['probe_seq'].max() + 1)
    s = g.set_index('probe_seq').reindex(full)
    s['filled'] = s['qdepth'].isna()
    filled = int(s['filled'].sum())
    s = s.ffill()
    return s, filled


def nominal_period_ms(csv):
    sent = read_kv(os.path.splitext(csv)[0] + '.sent')
    if sent and float(sent.get('rate_target', 0)) > 0:
        return 1000.0 / float(sent['rate_target'])
    return None


def load_run(csv, a):
    df = pd.read_csv(csv)
    series, filled = load_series(df, a.hop)
    q = series['qdepth'].to_numpy()
    in_burst, onsets, ends = label_bursts(q, a.Q, a.k, a.merge)
    period = a.period_ms or nominal_period_ms(csv)
    if period is None:
        period = float(np.median(np.diff(series['ktime_ns'].to_numpy()))) / 1e6
        print('%s: no .sent rate_target, using median arrival dt %.3f ms as the period'
              % (csv, period))
    gap, stall = flag_stalls(series['ktime_ns'].to_numpy(), series['filled'].to_numpy(),
                             period, a.stall_ms, getattr(a, 'stall_after', 0))
    return {'csv': csv, 'df': df, 'series': series, 'filled': filled, 'q': q,
            'in_burst': in_burst, 'onsets': onsets, 'ends': ends, 'gap': gap, 'stall': stall,
            'period_ms': period}


def write_samples(run, path):
    """One row per probe seq: every hop's qdepth/qtime, arrival gap, stall, labels."""
    s = run['series']
    out = pd.DataFrame({'probe_seq': s.index, 'ktime_ns': s['ktime_ns'].astype(np.int64),
                        'filled': s['filled'].astype(int)})
    for hop in sorted(run['df']['hop_index'].unique()):
        h, _ = load_series(run['df'], hop)
        h = h.reindex(s.index).ffill()
        out['qdepth_h%d' % hop] = h['qdepth'].to_numpy()
        out['qtime_us_h%d' % hop] = h['qtime_us'].to_numpy()
    out['arrival_gap_ms'] = run['gap']
    out['stall'] = run['stall'].astype(int)
    out['in_burst'] = run['in_burst'].astype(int)
    onset = np.zeros(len(s), dtype=int)
    onset[run['onsets']] = 1
    out['onset'] = onset
    out.to_csv(path, index=False, float_format='%.3f')


def plot(df, series, hop, in_burst, stall, sched, Q, path):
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
            if stall.any():
                ax.plot(bt[stall], np.full(int(stall.sum()), 0.97), '|', color='#404040', ms=6,
                        transform=ax.get_xaxis_transform())
        ax.plot(t, g['qdepth'], color='#2a6fb0', lw=1)
        ax.set_ylim(0, max(1, g['qdepth'].max()) * 1.05)
        ax.set_ylabel('s%d qdepth (pkts)' % g['swid'].iloc[0])
        ax.grid(axis='y', color='#e6e6e6', lw=0.8)
        ax.spines[['top', 'right']].set_visible(False)
    axes[-1, 0].set_xlabel('time since first probe (s)')
    title = 'Per-hop queue depth. Orange: labelled burst (hop %d, Q=%d), ticks: stalls' % (hop, Q)
    if sched is not None:
        title += ', gray: background on'
    axes[0, 0].set_title(title, loc='left', fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)


def plot_sweep(rows, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    colors = {'threshold': '#2a78d6', 'ewma_slope': '#eb6834'}   # palette slots 1, 2
    hs = sorted({r['h_samples'] for r in rows})
    ms = {r['h_samples']: r['h_ms'] for r in rows}
    fig, axes = plt.subplots(2, 2, figsize=(9, 6), sharex=True)
    panels = [('precision', 'precision'), ('recall', 'recall'), ('f1', 'F1'),
              ('mean_lead_ms', 'mean lead (ms)')]
    for ax, (key, label) in zip(axes.flat, panels):
        for name, c in colors.items():
            rr = sorted((r for r in rows if r['baseline'] == name), key=lambda r: r['h_samples'])
            ys = [np.nan if r[key] is None else r[key] for r in rr]
            ax.plot([r['h_samples'] for r in rr], ys, color=c, lw=1.5, marker='o', ms=4, label=name)
            if key == 'recall':
                ys = [np.nan if r['recall_no_stall'] is None else r['recall_no_stall'] for r in rr]
                ax.plot([r['h_samples'] for r in rr], ys, color=c, lw=1, ls='--', marker='o', ms=3,
                        label=name + ', no stall before onset')
        if key != 'mean_lead_ms':
            ax.set_ylim(0, 1.02)
        elif None not in ms.values():
            ax.plot(hs, [ms[h] for h in hs], color='#9a9a9a', lw=1, ls='--',
                    label='lead = h (upper bound)')
        ax.set_xscale('log')
        ax.set_xticks(hs)
        ax.set_xticklabels(['%d' % h if ms[h] is None else '%d\n%g ms' % (h, ms[h]) for h in hs])
        ax.minorticks_off()
        ax.set_ylabel(label)
        ax.grid(color='#e6e6e6', lw=0.8)
        ax.spines[['top', 'right']].set_visible(False)
        ax.legend(fontsize=7, frameon=False)
    for ax in axes[1]:
        ax.set_xlabel('horizon h (samples)')
    axes[0, 0].set_title('Baselines against the prediction horizon (pooled over runs)',
                         loc='left', fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)


def run_sweep(csvs, a, out):
    h_list = [int(x) for x in a.h_sweep.split(',')]
    thr = a.thr if a.thr is not None else a.Q / 2
    runs = [load_run(c, a) for c in csvs]
    rows = sweep_h(runs, h_list, a.Q, thr, a.alpha)
    res = {'runs': csvs, 'Q': a.Q, 'k': a.k, 'merge': a.merge, 'thr': thr, 'alpha': a.alpha,
           'hop_index': a.hop, 'stall_ms': a.stall_ms, 'stall_after': a.stall_after,
           'period_ms': {r['csv']: r['period_ms'] for r in runs},
           'stall_samples_frac': float(np.mean(np.concatenate([r['stall'] for r in runs]))),
           'rows': rows}
    with open(out + '.hsweep.json', 'w') as f:
        json.dump(res, f, indent=2)
    pd.DataFrame(rows).to_csv(out + '.hsweep.csv', index=False)
    plot_sweep(rows, out + '.hsweep.png')

    fmt = lambda v, p='%.3f': '-' if v is None else p % v
    print('%d runs, Q=%d k=%d merge=%d thr=%g alpha=%g, %.2f%% of samples in a stall'
          % (len(runs), a.Q, a.k, a.merge, thr, a.alpha, 100 * res['stall_samples_frac']))
    print('%5s %6s %-11s %7s %7s %6s %6s %6s %8s %7s %9s' % (
        'h_smp', 'h_ms', 'baseline', 'alarms', 'bursts', 'prec', 'recall', 'f1', 'lead_ms',
        'stall<h', 'rec_clean'))
    for r in rows:
        print('%5d %6s %-11s %7d %7d %6s %6s %6s %8s %7d %9s' % (
            r['h_samples'], fmt(r['h_ms'], '%g'), r['baseline'], r['alarms'], r['bursts'], fmt(r['precision']),
            fmt(r['recall']), fmt(r['f1']), fmt(r['mean_lead_ms'], '%.2f'),
            r['bursts_stall_before'], fmt(r['recall_no_stall'])))
    print('wrote %s.hsweep.{json,csv,png}' % out)


def run_single(csv, a, out):
    if a.h is None:
        sys.exit('--h is required without --h-sweep')
    thr = a.thr if a.thr is not None else a.Q / 2
    run = load_run(csv, a)
    series, q, in_burst, onsets, ends = run['series'], run['q'], run['in_burst'], run['onsets'], run['ends']
    dt_ms = float(np.median(np.diff(series['ktime_ns'].to_numpy()))) / 1e6
    stall, gap = run['stall'], run['gap']
    sb = stall_before(onsets, stall, a.h)
    res = {
        'csv': csv, 'hop_index': a.hop, 'swid': int(series['swid'].iloc[0]),
        'Q': a.Q, 'k': a.k, 'merge': a.merge, 'h': a.h, 'thr': thr, 'alpha': a.alpha,
        'samples': len(q), 'filled_samples': run['filled'], 'median_dt_ms': dt_ms,
        'bursts': len(onsets), 'burst_samples_frac': float(in_burst.mean()),
        'mean_burst_len_samples': float(np.mean(ends - onsets)) if len(onsets) else None,
        'stall_ms': a.stall_ms, 'stall_after': a.stall_after,
        'stalls': int(np.sum(stall & ~series['filled'].to_numpy())),
        'stall_samples_frac': float(stall.mean()),
        'max_arrival_gap_ms': float(np.nanmax(gap)) if np.isfinite(gap).any() else None,
        'bursts_stall_before': int(sb.sum()),
        'threshold': score(threshold_alarms(q, thr), in_burst, onsets, a.h, dt_ms),
        'ewma_slope': score(ewma_alarms(q, a.Q, a.h, a.alpha), in_burst, onsets, a.h, dt_ms),
    }

    sched = pd.read_csv(a.sched) if a.sched else None
    plot(run['df'], series, a.hop, in_burst, stall, sched, a.Q, out + '.qdepth.png')
    with open(out + '.results.json', 'w') as f:
        json.dump(res, f, indent=2)
    if a.samples:
        write_samples(run, out + '.samples.csv')

    print('swid %d: %d samples (%d filled), dt %.3f ms, %d bursts (Q=%d, k=%d, merge=%d), %.1f%% in burst'
          % (res['swid'], res['samples'], run['filled'], dt_ms, res['bursts'], a.Q, a.k, a.merge,
             100 * res['burst_samples_frac']))
    print('stalls (gap >= expected + %g ms): %d, max gap %s ms, %.2f%% of samples flagged, '
          '%d of %d bursts have a stall in the h samples before onset'
          % (a.stall_ms, res['stalls'], '-' if res['max_arrival_gap_ms'] is None
             else '%.1f' % res['max_arrival_gap_ms'], 100 * res['stall_samples_frac'],
             res['bursts_stall_before'], res['bursts']))
    fmt = lambda v, p='%.3f': '-' if v is None else p % v
    print('%-11s %7s %7s %7s %7s %7s %10s %9s' %
          ('baseline', 'alarms', 'bursts', 'prec', 'recall', 'f1', 'lead_smp', 'lead_ms'))
    for name in ('threshold', 'ewma_slope'):
        r = res[name]
        print('%-11s %7d %7d %7s %7s %7s %10s %9s' % (
            name, r['alarms'], r['bursts'], fmt(r['precision']), fmt(r['recall']), fmt(r['f1']),
            fmt(r['mean_lead_samples'], '%.2f'), fmt(r['mean_lead_ms'], '%.2f')))
    print('wrote %s.results.json and %s.qdepth.png%s'
          % (out, out, ' and %s.samples.csv' % out if a.samples else ''))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('csv', nargs='*', help='run CSV(s); several only with --h-sweep')
    ap.add_argument('--Q', type=int, required=True, help='burst threshold, packets')
    ap.add_argument('--k', type=int, required=True, help='minimum burst length, samples')
    ap.add_argument('--h', type=int, help='prediction horizon, samples (single-run mode)')
    ap.add_argument('--h-sweep', nargs='?', const=H_SWEEP_DEFAULT, default=None,
                    help='comma-separated horizons in samples (default %s)' % H_SWEEP_DEFAULT)
    ap.add_argument('--split', help='split.json from analysis/split.py; adds its runs')
    ap.add_argument('--part', default='test', choices=('train', 'test'), help='which part of --split')
    ap.add_argument('--merge', type=int, default=50,
                    help='join bursts less than this many samples apart (0 = off)')
    ap.add_argument('--thr', type=float, help='threshold baseline level (default Q/2)')
    ap.add_argument('--alpha', type=float, default=0.2, help='EWMA weight')
    ap.add_argument('--hop', type=int, default=0, help='hop_index to analyse (0 = s1)')
    ap.add_argument('--stall-ms', type=float, default=4.0,
                    help='arrival gap beyond the expected spacing that counts as a stall')
    ap.add_argument('--stall-after', type=int, default=64,
                    help='also flag the first run of missing probes starting within this many '
                         'samples after a gap (0 = off)')
    ap.add_argument('--period-ms', type=float,
                    help='probe period, for h in ms in --h-sweep (default from .sent)')
    ap.add_argument('--sched', help='burst schedule CSV, only used for the plot')
    ap.add_argument('--samples', action='store_true', help='also write <out>.samples.csv')
    ap.add_argument('--out', help='output prefix (default: csv path without .csv)')
    a = ap.parse_args()

    csvs = list(a.csv)
    if a.split:
        with open(a.split) as f:
            csvs += [p + '.csv' for p in json.load(f)[a.part]]
    if not csvs:
        sys.exit('no run CSV given')
    if a.out is None and len(csvs) > 1:
        sys.exit('--out is required with more than one run')
    out = a.out or os.path.splitext(csvs[0])[0]

    if a.h_sweep is not None:
        run_sweep(csvs, a, out)
    elif len(csvs) != 1:
        sys.exit('several runs need --h-sweep')
    else:
        run_single(csvs[0], a, out)


if __name__ == '__main__':
    main()
