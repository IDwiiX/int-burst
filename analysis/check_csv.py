#!/usr/bin/env python3
# Check one run against the milestone-1 acceptance criteria.
#   .venv/bin/python analysis/check_csv.py data/r1
# Reads data/r1.csv and data/r1.meta (collector), plus data/r1.sent (probe
# sender) and data/r1.sched (burst driver) if they exist.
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
                    help='allowed fraction of sent probes missing at XDP')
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
            n = int(sent['sent'])
            loss = (n - int_pkts) / n if n else 1.0
            check('int_pkts ~ sent', abs(loss) <= a.max_loss,
                  'sent=%d int_pkts=%d missing=%.3f%% (achieved %s pps)' %
                  (n, int_pkts, 100 * loss, sent['rate_achieved']))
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
        q_on, q_off = s1['qdepth'].to_numpy()[m], s1['qdepth'].to_numpy()[~m]
        print('     s1 qdepth burst on : %s' % qstats(q_on))
        print('     s1 qdepth burst off: %s' % qstats(q_off))
        if len(q_on) and len(q_off):
            check('s1 queue rises with bursts', q_on.mean() > q_off.mean() and
                  np.percentile(q_off, 50) <= 1,
                  'mean on %.2f vs off %.2f' % (q_on.mean(), q_off.mean()))
    else:
        print('     s1 qdepth (no schedule): %s' % qstats(s1['qdepth'].to_numpy()))

    for hop, g in df.groupby('hop_index'):
        print('     hop %d swid %d qdepth %s' % (hop, g['swid'].iloc[0], qstats(g['qdepth'].to_numpy())))

    sys.exit(0 if all(results) else 1)


if __name__ == '__main__':
    main()
