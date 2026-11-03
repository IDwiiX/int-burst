#!/usr/bin/env python3
# Fluid model of s1's port-3 queue under the multi-flow background workload.
#   .venv/bin/python analysis/fluid.py [--seeds 1-20] [--duration 60] [--out data/fluid/m2.csv]
# Parameters default to config/testbed.env (any flag overrides them). The
# schedule comes from traffic/udp_burst.flow_schedule, so a seed's schedule here
# is exactly what udp_burst.py sends for that seed.
#
# Between ON/OFF edges the arrival rate A is constant (probes + active flows),
# so the queue moves linearly at A - R, clipped to [0, depth]. It is sampled at
# the probe times (probes start t_probe0 after the background sender, as in
# scripts/gen_dataset.sh). Per seed:
#   full_frac     share of samples with depth >= depth - 4 (check_csv's "full")
#   probe_loss    at the depth cap, a share (A - R) / A of all arrivals is dropped
#   bursts        analyze.label_bursts on the sampled depth (Q, k, merge)
#   ramps         maximal intervals of rising queue that start below Q and rise
#                 >= 2 packets; ramps_reach_Q / hit_share: those that reach Q
#   slope_p50     median initial slope of ramps that reach Q, packets per sample
# Writes one row per seed to --out, with the parameters as '# key=value' lines.
import argparse
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'traffic'))
sys.path.insert(0, HERE)
from analyze import label_bursts  # noqa: E402
from udp_burst import flow_schedule  # noqa: E402

ENV_KEYS = {'PROBE_RATE': 'probe', 'SHAPE_RATE': 'R', 'DEPTH': 'depth', 'BG_FLOWS': 'flows',
            'BG_RATE_MIN': 'rate_min', 'BG_RATE_MAX': 'rate_max', 'ON_MEDIAN': 'on_median',
            'ON_SIGMA': 'on_sigma', 'ON_MIN': 'on_min', 'ON_MAX': 'on_max',
            'OFF_MEAN': 'off_mean', 'DUR': 'duration'}


def read_env(path):
    """KEY=${KEY:-value} or KEY=value lines of a shell env file -> {param: float}."""
    out = {}
    if not os.path.exists(path):
        return out
    with open(path) as f:
        for line in f:
            m = re.match(r'^([A-Z_]+)=(?:\$\{\1:-([^}]*)\}|([^\s#]*))', line.strip())
            if m and m.group(1) in ENV_KEYS:
                out[ENV_KEYS[m.group(1)]] = float(m.group(2) if m.group(2) is not None else m.group(3))
    return out


def simulate(sched, dur, R, probe, depth, t_probe0, period):
    """Samples (ts, depth, arrival rate) at probe times, and ramps [q_start, q_max, net]."""
    end = t_probe0 + dur
    ev = {0.0: 0.0, t_probe0: probe, end: 0.0}
    for s, e, r, _ in sched:
        ev[s] = ev.get(s, 0.0) + r
        ev[e] = ev.get(e, 0.0) - r
    times = sorted(t for t in ev if t <= end)
    ts = t_probe0 + period * np.arange(int(round(dur / period)))
    qs = np.zeros(len(ts))
    arr = np.zeros(len(ts))
    q, A, cur, ramps = 0.0, 0.0, None, []
    for k, t0 in enumerate(times[:-1]):
        A += ev[t0]
        t1 = times[k + 1]
        net = A - R
        m = (ts >= t0) & (ts < t1)
        qs[m] = np.clip(q + net * (ts[m] - t0), 0, depth)
        arr[m] = A
        q_end = min(depth, max(0.0, q + net * (t1 - t0)))
        if net > 0 and t1 > t_probe0:
            if cur is None:
                cur = [q, q_end, net]
            cur[1] = max(cur[1], q_end)
        elif cur is not None:
            ramps.append(cur)
            cur = None
        q = q_end
    if cur is not None:
        ramps.append(cur)
    return ts, qs, arr, ramps


def metrics(sched, dur, R, probe, depth, t_probe0, period, Q, k, merge):
    ts, qs, arr, ramps = simulate(sched, dur, R, probe, depth, t_probe0, period)
    at_cap = (qs >= depth - 1e-6) & (arr > R)
    _, onsets, _ = label_bursts(np.floor(qs), Q, k, merge)
    rr = [r for r in ramps if r[0] < Q and r[1] - r[0] >= 2]
    hit = [r for r in rr if r[1] >= Q]
    return {
        'full_frac': float(np.mean(qs >= depth - 4)),
        'probe_loss': float(np.mean(np.where(at_cap, (arr - R) / np.maximum(arr, 1), 0.0))),
        'bursts': len(onsets), 'ramps': len(rr), 'ramps_reach_Q': len(hit),
        'hit_share': len(hit) / len(rr) if rr else None,
        'slope_p50': float(np.median([r[2] * period for r in hit])) if hit else None,
        'mean_pps': float(arr.mean()), 'peak_pps': float(arr.max()),
    }


def parse_seeds(s):
    out = []
    for part in s.split(','):
        lo, _, hi = part.partition('-')
        out += list(range(int(lo), int(hi or lo) + 1))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--env', default=os.path.join(HERE, '..', 'config', 'testbed.env'))
    ap.add_argument('--seeds', default='1-20', help='e.g. 1-20 or 1,3,5')
    ap.add_argument('--out', help='per-seed CSV (default: print only)')
    ap.add_argument('--t-probe0', type=float, default=0.977,
                    help='probe start after the background sender, s')
    ap.add_argument('--Q', type=int, default=20)
    ap.add_argument('--k', type=int, default=5)
    ap.add_argument('--merge', type=int, default=50)
    for name in ENV_KEYS.values():
        ap.add_argument('--' + name.replace('_', '-'), type=float)
    a = ap.parse_args()
    p = read_env(a.env)
    for name in ENV_KEYS.values():
        if getattr(a, name) is not None:
            p[name] = getattr(a, name)
    missing = [n for n in ENV_KEYS.values() if n not in p]
    if missing:
        sys.exit('missing parameters (not in %s or flags): %s' % (a.env, ', '.join(missing)))
    period = 1.0 / p['probe']
    dur = p['duration']

    rows = []
    for seed in parse_seeds(a.seeds):
        sched = flow_schedule(seed, int(p['flows']), dur + 2, p['on_median'], p['on_sigma'],
                              p['on_min'], p['on_max'], p['off_mean'], p['rate_min'], p['rate_max'])
        m = metrics(sched, dur, p['R'], p['probe'], p['depth'], a.t_probe0, period, a.Q, a.k, a.merge)
        rows.append(dict(seed=seed, duration_s=dur, **m))

    cols = ['seed', 'duration_s', 'full_frac', 'probe_loss', 'bursts', 'ramps', 'ramps_reach_Q',
            'hit_share', 'slope_p50', 'mean_pps', 'peak_pps']
    fmt = lambda v: '' if v is None else ('%.4f' % v if isinstance(v, float) else str(v))
    if a.out:
        os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True)
        with open(a.out, 'w') as f:
            for kv in sorted(p.items()) + [('t_probe0', a.t_probe0), ('Q', a.Q), ('k', a.k),
                                           ('merge', a.merge), ('seeds', a.seeds)]:
                f.write('# %s=%s\n' % kv)
            f.write(','.join(cols) + '\n')
            for r in rows:
                f.write(','.join(fmt(r[c]) for c in cols) + '\n')
    g = lambda c: np.array([r[c] for r in rows if r[c] is not None], dtype=float)
    print('%d seeds x %g s: full %.1f%% (%.1f-%.1f), probe loss %.2f%% (max %.2f), bursts/run %.1f '
          '(%d-%d, total %d), ramps/run %.1f, reaching Q %.0f%% (%.0f-%.0f), slope p50 %.2f pkt/sample, '
          'mean %.0f pps, peak %.0f pps'
          % (len(rows), dur, 100 * g('full_frac').mean(), 100 * g('full_frac').min(),
             100 * g('full_frac').max(), 100 * g('probe_loss').mean(), 100 * g('probe_loss').max(),
             g('bursts').mean(), g('bursts').min(), g('bursts').max(), g('bursts').sum(),
             g('ramps').mean(), 100 * g('hit_share').mean(), 100 * g('hit_share').min(),
             100 * g('hit_share').max(), np.median(g('slope_p50')), g('mean_pps').mean(),
             g('peak_pps').max()))
    if a.out:
        print('wrote %s' % a.out)


if __name__ == '__main__':
    main()
