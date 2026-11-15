#!/usr/bin/env python3
# Check one run against the acceptance criteria.
#   .venv/bin/python analysis/check_csv.py data/r1 [--depth 64]
# Reads data/r1.csv and data/r1.meta (collector), plus data/r1.sent (probe
# sender) and data/r1.sched (background sender) if they exist.
#
# Probe loss is split by s1's queue state when the probe entered it. Tail drops
# at a full queue are part of the phenomenon; loss anywhere else means a broken
# path. A missing probe's enqueue time is the previous received probe's
# (egress_ts - qtime) plus one period per missing seq; the queue depth then is
# the depth seen by the last probe that departed before it. "Full" means that
# depth is >= --depth - --full-margin. Checks: not-full loss <= --max-loss (1%),
# total loss <= --max-total-loss (10%).
import argparse
import os
import sys

import numpy as np
import pandas as pd


def read_kv(path):
    if not os.path.exists(path):
        return None
    out = {}
    with open(path) as f:
        for line in f:
            if '=' in line:
                k, v = line.rstrip('\n').split('=', 1)
                out[k] = v
    return out


def on_mask(ktime, sched):
    """True for samples taken while iperf3 was running."""
    mask = np.zeros(len(ktime), dtype=bool)
    t = sched['t_mono_ns'].to_numpy()
    s = sched['state'].to_numpy()
    for i in range(len(t)):
        if s[i] == 1:
            stop = t[i + 1] if i + 1 < len(t) else np.iinfo(np.int64).max
            mask |= (ktime >= t[i]) & (ktime < stop)
    return mask


def loss_by_queue_state(h0, n_sent, period_us, full_depth):
    """h0: hop-0 rows with probe_seq, qdepth, qtime_us, egress_ts_us (low 32 bits).
    Probes 0..n_sent-1 were sent; count the missing ones by queue state at enqueue."""
    h = h0.sort_values('probe_seq').drop_duplicates('probe_seq')
    seq = h['probe_seq'].to_numpy()
    q = h['qdepth'].to_numpy()
    eg = np.unwrap(h['egress_ts_us'].to_numpy().astype(float), period=2**32)
    enq = eg - h['qtime_us'].to_numpy()
    recv = np.zeros(n_sent, dtype=bool)
    recv[seq[seq < n_sent]] = True
    miss = np.flatnonzero(~recv)
    lost_full = 0
    if len(miss) and len(seq):
        i = np.searchsorted(seq, miss)            # next received; i - 1 is the previous one
        has_prev = i > 0
        ip = np.clip(i - 1, 0, len(seq) - 1)
        inx = np.clip(i, 0, len(seq) - 1)
        t = np.where(has_prev, enq[ip] + (miss - seq[ip]) * period_us,
                     enq[inx] - (seq[inx] - miss) * period_us)
        order = np.argsort(eg)
        j = np.searchsorted(eg[order], t, side='right') - 1
        depth = np.where(j >= 0, q[order][np.clip(j, 0, None)], 0)
        lost_full = int(np.sum(depth >= full_depth))
    lost = len(miss)
    return {'lost': lost, 'lost_full': lost_full, 'lost_not_full': lost - lost_full,
            'loss': lost / n_sent if n_sent else 0.0,
            'loss_full': lost_full / n_sent if n_sent else 0.0,
            'loss_not_full': (lost - lost_full) / n_sent if n_sent else 0.0}


def data_queue_depth(s1):
    """Depth of the queue that holds the data, per s1 hop row: the probe's own
    qdepth when it shares that queue, last_data_qdepth when every probe took
    the priority queue (v2 files, flags bit 0), where its own depth is ~0."""
    if 'flags' in s1.columns and len(s1):
        f = s1['flags'].to_numpy(dtype=float, na_value=np.nan)
        if not np.isnan(f).any() and (f.astype(int) & 1).all():
            return s1['last_data_qdepth'].to_numpy(dtype=float)
    return s1['qdepth'].to_numpy()


def qstats(q):
    if len(q) == 0:
        return 'n=0'
    return 'n=%d mean=%.2f p50=%.0f p99=%.0f max=%d' % (
        len(q), q.mean(), np.percentile(q, 50), np.percentile(q, 99), q.max())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('run', help='path prefix, e.g. data/r1')
    ap.add_argument('--swids', default='1,2', help='expected swid per hop_index, path order')
    ap.add_argument('--max-loss', type=float, default=0.01,
                    help='allowed probe loss while s1\'s queue was not full, fraction of sent')
    ap.add_argument('--max-total-loss', type=float, default=0.10,
                    help='allowed probe loss in total, tail drops included')
    ap.add_argument('--depth', type=int, default=64, help='s1 port 3 queue depth (packets)')
    ap.add_argument('--full-margin', type=int, default=4,
                    help='queue counts as full at depth - margin packets or more')
    a = ap.parse_args()

    swids = [int(x) for x in a.swids.split(',')]
    nhops = len(swids)
    df = pd.read_csv(a.run + '.csv')
    meta = read_kv(a.run + '.meta')
    sent = read_kv(a.run + '.sent')
    results = []

    def check(name, ok, detail):
        results.append(ok)
        print('%-4s %-28s %s' % ('PASS' if ok else 'FAIL', name, detail))

    per_probe = df.groupby('probe_seq').size()
    bad = per_probe[per_probe != nhops]
    check('hops per probe', len(bad) == 0,
          '%d probes, %d with != %d rows' % (len(per_probe), len(bad), nhops))

    want = df['hop_index'].map(dict(enumerate(swids)))
    wrong = int((want != df['swid']).sum())
    check('swid by hop_index', wrong == 0, 'expected %s, %d rows differ' % (swids, wrong))

    dk = np.diff(df['ktime_ns'].to_numpy())
    check('ktime_ns monotonic', bool((dk >= 0).all()), '%d decreasing steps' % int((dk < 0).sum()))

    check('rows = hops x probes', len(df) == nhops * len(per_probe),
          '%d rows, %d probes' % (len(df), len(per_probe)))

    if meta:
        int_pkts, rb_fail = int(meta['int_pkts']), int(meta['rb_fail'])
        check('rb_fail == 0', rb_fail == 0, 'rb_fail=%d' % rb_fail)
        check('records == csv rows', int(meta['records']) == len(df),
              'records=%s rows=%d' % (meta['records'], len(df)))
        print('     xdp_mode=%s pass_int=%s pkts=%s' %
              (meta['xdp_mode'], meta['pass_int'], meta['pkts']))
        if sent:
            n = int(sent['last_seq']) + 1
            full_depth = a.depth - a.full_margin
            ls = loss_by_queue_state(df[df['hop_index'] == 0], n,
                                     1e6 / float(sent['rate_target']), full_depth)
            print('     sent=%s int_pkts=%d (achieved %s pps); probe loss total=%.4f '
                  'at_full=%.4f not_full=%.4f (full: depth >= %d at enqueue)' %
                  (sent['sent'], int_pkts, sent['rate_achieved'], ls['loss'], ls['loss_full'],
                   ls['loss_not_full'], full_depth))
            check('probe loss, queue not full', ls['loss_not_full'] <= a.max_loss,
                  '%d of %d = %.3f%% (limit %.1f%%)' %
                  (ls['lost_not_full'], n, 100 * ls['loss_not_full'], 100 * a.max_loss))
            check('probe loss, total', ls['loss'] <= a.max_total_loss,
                  '%d of %d = %.3f%% (limit %.1f%%)' %
                  (ls['lost'], n, 100 * ls['loss'], 100 * a.max_total_loss))
    else:
        print('     no %s.meta, skipping counter checks' % a.run)

    seqs = per_probe.index.to_numpy()
    gaps = int((np.diff(seqs) > 1).sum())
    print('     seq range %d..%d, %d gaps' % (seqs.min(), seqs.max(), gaps))

    # Queue behaviour at the first hop (s1, the bottleneck).
    s1 = df[df['hop_index'] == 0]
    if os.path.exists(a.run + '.sched'):
        sched = pd.read_csv(a.run + '.sched')
        m = on_mask(s1['ktime_ns'].to_numpy(), sched)
        dq = data_queue_depth(s1)
        q_on, q_off = dq[m], dq[~m]
        print('     s1 qdepth burst on : %s' % qstats(q_on))
        print('     s1 qdepth burst off: %s' % qstats(q_off))
        if len(q_on) and len(q_off):
            check('s1 queue rises with bursts', q_on.mean() > q_off.mean() and
                  np.percentile(q_off, 50) <= 1,
                  'mean on %.2f vs off %.2f' % (q_on.mean(), q_off.mean()))
    else:
        print('     s1 qdepth (no schedule): %s' % qstats(data_queue_depth(s1)))

    for hop, g in df.groupby('hop_index'):
        print('     hop %d swid %d qdepth %s' % (hop, g['swid'].iloc[0], qstats(g['qdepth'].to_numpy())))

    sys.exit(0 if all(results) else 1)


if __name__ == '__main__':
    main()
