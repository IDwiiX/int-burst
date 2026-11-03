#!/usr/bin/env python3
# Summarise a forwarding benchmark (scripts/bench.sh) and suggest an operating point.
#   .venv/bin/python analysis/bench.py [data/bench] [--probe 1000] [--frac 0.7]
# Reads <dir>/<path>-<rate>-<rep>.{bsent,recv,rxb}. Paths: self (sender to a sink
# in its own netns, no switch), s1 (h11 -> h1), s2 (h22 -> h2), s1s2 (h11 -> h22).
# Switch loss = (sent - unique - sock_drops) / sent: packets the sink socket
# dropped did make it through the switches.
# A rate passes if, over the reps, its median switch loss is below --max-loss
# and its median one-way delay is at most --delay-factor (3) times the median
# delay at the lowest rate. Loss alone misses the knee: BMv2 queues internally,
# so at saturation delay jumps from ~1 ms to tens of ms while loss is still <1%.
# Ceiling C of a path: the highest rate such that it and every lower rate pass.
# Writes <dir>/summary.json and <dir>/bench.png.
import argparse
import glob
import json
import math
import os
import statistics
import sys

sys.path.insert(0, os.path.dirname(__file__))
from check_csv import read_kv  # noqa: E402

PATHS = ('self', 's1', 's2', 's1s2')
LABELS = {'self': 'sender only (loopback)', 's1': 's1 only', 's2': 's2 only', 's1s2': 's1 + s2'}
# Reference palette slots 1-4 (dataviz skill, light mode), fixed order per path.
COLORS = {'s1': '#2a78d6', 's2': '#eb6834', 's1s2': '#1baf7a', 'self': '#eda100'}


def parse_name(stem):
    path, rate, rep = stem.rsplit('-', 2)
    return path, int(rate), int(rep)


def _int(v):
    try:
        return int(v)
    except (TypeError, ValueError):
        return 0


def switch_loss(bsent, recv):
    sent = int(bsent['sent'])
    lost = sent - int(recv['unique']) - _int(recv.get('sock_drops'))
    return lost / sent if sent else 1.0


def _passes(losses, max_loss, delays, factor):
    """{rate: bool}. delays: {rate: [delay per rep]} or None (loss only)."""
    limit = None
    if delays:
        base = [d for d in delays.get(min(losses), []) if d is not None] if losses else []
        limit = factor * statistics.median(base) if base else None
    out = {}
    for r, ls in losses.items():
        ok = statistics.median(ls) < max_loss
        d = [x for x in (delays or {}).get(r, []) if x is not None]
        if ok and limit is not None and d:
            ok = statistics.median(d) <= limit
        out[r] = ok
    return out


def ceiling(losses, max_loss=0.01, delays=None, factor=3.0):
    """losses: {rate: [loss per rep]} -> highest passing rate with no failure below."""
    ok = _passes(losses, max_loss, delays, factor)
    best = None
    for r in sorted(losses):
        if not ok[r]:
            break
        best = r
    return best


def fine_rates(losses, max_loss=0.01, step=100, delays=None, factor=3.0):
    """100 pps steps strictly between the ceiling and the first failing rate."""
    rates = sorted(losses)
    ok = _passes(losses, max_loss, delays, factor)
    c = ceiling(losses, max_loss, delays, factor)
    fail = [r for r in rates if not ok[r] and (c is None or r > c)]
    if not fail:
        return []
    lo = c if c is not None else 0
    return list(range(lo + step, fail[0], step))


def operating_point(c_s1, c_s2, probe=1000, frac=0.7, step=50, min_bg=300):
    """Rates with probe + bg <= frac*C_s1, R <= frac*C_s2, probe < R < probe + bg.
    R = probe + bg/2, so the queue fills during ON as fast as it drains during OFF
    (unless the s2 cap lowers R). None if no such point exists."""
    fl = lambda x: int(math.floor(x / step + 1e-9) * step)
    bg = fl(frac * c_s1 - probe)
    r_cap = fl(frac * c_s2)
    if bg < min_bg or r_cap <= probe:
        return None
    R = min(probe + fl(bg / 2), r_cap)
    if not probe < R < probe + bg:
        return None
    return {'probe': probe, 'bg': bg, 'R': R, 's1_load': probe + bg, 's2_load': R,
            'fill_pps': probe + bg - R, 'drain_pps': R - probe, 'frac': frac}


def load(d):
    runs = []
    for p in sorted(glob.glob(os.path.join(d, '*.bsent'))):
        stem = os.path.basename(p)[:-len('.bsent')]
        try:
            path, rate, rep = parse_name(stem)
        except ValueError:
            continue
        bsent, recv = read_kv(p), read_kv(os.path.join(d, stem + '.recv'))
        if recv is None:
            print('no .recv for %s, skipped' % stem)
            continue
        delay = None
        rxb = os.path.join(d, stem + '.rxb')
        if os.path.exists(rxb):
            with open(rxb) as f:
                rows = f.read().split('\n')[1:]
            vals = [r.split(',') for r in rows if r]
            if vals:
                delay = (float(vals[0][4]), float(vals[0][5]))
        runs.append({
            'path': path, 'rate': rate, 'rep': rep,
            'offered_pps': float(bsent['achieved_pps_p50']) if bsent.get('achieved_pps_p50') not in
            (None, 'None') else None,
            'sent': int(bsent['sent']), 'unique': int(recv['unique']),
            'sock_drops': _int(recv.get('sock_drops')), 'loss': switch_loss(bsent, recv),
            'late': int(bsent['late']),
            'delay_mean_us': delay[0] if delay else None, 'delay_max_us': delay[1] if delay else None,
        })
    return runs


def plot(by_path, ceilings, max_loss, delay_factor, out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(14, 3.8))
    top = 0
    for path in PATHS:
        if path not in by_path:
            continue
        rates = sorted(by_path[path])
        off = [statistics.median(x['offered_pps'] or x['rate'] for x in by_path[path][r]) for r in rates]
        loss = [statistics.median(x['loss'] for x in by_path[path][r]) for r in rates]
        dlv = [o * (1 - l) for o, l in zip(off, loss)]
        dly = [statistics.median([x['delay_mean_us'] for x in by_path[path][r]
                                  if x['delay_mean_us'] is not None] or [np.nan]) / 1e3
               for r in rates]
        top = max(top, max(off))
        kw = dict(color=COLORS[path], lw=1.5, marker='o', ms=4, label=LABELS[path])
        ax1.plot(off, dlv, **kw)
        ax2.plot(off, [100 * l for l in loss], **kw)
        ax3.plot(off, dly, **kw)
        ax1.annotate(path, (off[-1], dlv[-1]), xytext=(4, 0), textcoords='offset points',
                     fontsize=8, color='#555555', va='center')
        if ceilings.get(path):
            ax1.axvline(ceilings[path], color=COLORS[path], lw=0.8, ls=':')
    ax1.plot([0, top], [0, top], color='#9a9a9a', lw=1, ls='--', label='delivered = offered')
    ax2.axhline(100 * max_loss, color='#9a9a9a', lw=1, ls='--', label='%g%% loss' % (100 * max_loss))
    ax1.set_xlabel('offered (pkt/s)')
    ax1.set_ylabel('delivered (pkt/s)')
    ax1.set_title('Delivered vs offered, median of reps (dotted: ceiling)', loc='left', fontsize=10)
    ax2.set_xlabel('offered (pkt/s)')
    ax2.set_ylabel('switch loss (%)')
    ax2.set_title('Loss, excluding sink socket drops', loc='left', fontsize=10)
    ax3.set_xlabel('offered (pkt/s)')
    ax3.set_ylabel('mean one-way delay (ms, log)')
    ax3.set_title('Delay (ceiling: <= %gx the lowest-rate delay)' % delay_factor,
                  loc='left', fontsize=10)
    for ax in (ax1, ax2, ax3):
        ax.grid(color='#e6e6e6', lw=0.8)
        ax.spines[['top', 'right']].set_visible(False)
        ax.set_xlim(left=0)
        if ax is not ax3:
            ax.set_ylim(bottom=0)
    ax3.set_yscale('log')
    ax2.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(out, dpi=150)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('dir', nargs='?', default='data/bench')
    ap.add_argument('--max-loss', type=float, default=0.01)
    ap.add_argument('--delay-factor', type=float, default=3.0,
                    help='max median delay as a multiple of the lowest-rate delay')
    ap.add_argument('--frac', type=float, default=0.7, help='max load as a fraction of C')
    ap.add_argument('--probe', type=int, default=1000, help='probe rate to plan for, pkt/s')
    a = ap.parse_args()

    runs = load(a.dir)
    if not runs:
        sys.exit('no runs in %s' % a.dir)
    by_path = {}
    for r in runs:
        by_path.setdefault(r['path'], {}).setdefault(r['rate'], []).append(r)

    res = {'max_loss': a.max_loss, 'delay_factor': a.delay_factor, 'paths': {}, 'ceilings': {}}
    for path in PATHS:
        if path not in by_path:
            continue
        losses = {rate: [x['loss'] for x in v] for rate, v in by_path[path].items()}
        delays = {rate: [x['delay_mean_us'] for x in v] for rate, v in by_path[path].items()}
        c = ceiling(losses, a.max_loss, delays, a.delay_factor)
        res['ceilings'][path] = c
        res['ceilings_loss_only'] = res.get('ceilings_loss_only', {})
        res['ceilings_loss_only'][path] = ceiling(losses, a.max_loss)
        res['paths'][path] = {'fine_rates': fine_rates(losses, a.max_loss, delays=delays,
                                                       factor=a.delay_factor), 'rates': {}}
        note = ' (highest rate tested, so a lower bound)' if c is not None and c == max(losses) else ''
        res['paths'][path]['ceiling_is_lower_bound'] = bool(note)
        print('\n%s (%s): ceiling %s pkt/s%s (loss only: %s)'
              % (path, LABELS[path], c, note, res['ceilings_loss_only'][path]))
        print('  %6s %4s %9s %22s %10s %9s %11s %11s' % (
            'rate', 'reps', 'offered', 'loss% med (min-max)', 'sockdrop', 'late', 'delay_us', 'dmax_us'))
        for rate in sorted(by_path[path]):
            v = by_path[path][rate]
            med = lambda k: statistics.median(x[k] for x in v if x[k] is not None) \
                if any(x[k] is not None for x in v) else None
            row = {'reps': len(v), 'offered_pps': med('offered_pps'), 'loss_median': med('loss'),
                   'loss_min': min(x['loss'] for x in v), 'loss_max': max(x['loss'] for x in v),
                   'sock_drops': sum(x['sock_drops'] for x in v), 'late': sum(x['late'] for x in v),
                   'delay_mean_us': med('delay_mean_us'), 'delay_max_us': med('delay_max_us')}
            res['paths'][path]['rates'][rate] = row
            f = lambda x, p='%.0f': '-' if x is None else p % x
            print('  %6d %4d %9s %8.2f (%5.2f-%5.2f) %10d %9d %11s %11s' % (
                rate, row['reps'], f(row['offered_pps']), 100 * row['loss_median'],
                100 * row['loss_min'], 100 * row['loss_max'], row['sock_drops'], row['late'],
                f(row['delay_mean_us']), f(row['delay_max_us'])))
        if res['paths'][path]['fine_rates']:
            print('  fine pass: RATES="%s"' % ' '.join(map(str, res['paths'][path]['fine_rates'])))

    C = res['ceilings']
    for sw in ('s1', 's2', 's1s2'):
        if C.get(sw) and C.get('self') and C['self'] <= C[sw]:
            print('\nWARNING: %s ceiling %d is not below the sender-only ceiling %d; it is a '
                  'lower bound set by the sender, not by BMv2.' % (sw, C[sw], C['self']))
    # Traffic in the real runs crosses both switches, so cap each by the joint path too.
    cs = [C.get(k) for k in ('s1', 's1s2') if C.get(k)]
    cr = [C.get(k) for k in ('s2', 's1s2') if C.get(k)]
    if cs and cr:
        c_s1, c_s2 = min(cs), min(cr)
        ops = [op for op in (operating_point(c_s1, c_s2, probe=p, frac=a.frac)
                             for p in (a.probe, a.probe // 2)) if op]
        res['operating_points'] = ops
        res['c_s1_used'], res['c_s2_used'] = c_s1, c_s2
        print('\nC_s1 = %d, C_s2 = %d (each capped by s1s2 when measured)' % (c_s1, c_s2))
        for op in ops:
            print('option: probe %(probe)d pps, background %(bg)d pps, R %(R)d pps -> s1 load '
                  '%(s1_load)d, s2 load %(s2_load)d, queue fills at %(fill_pps)d and drains at '
                  '%(drain_pps)d pps' % op)
        if not ops:
            print('no operating point with probe >= %d pps fits %.0f%% of capacity' %
                  (a.probe // 2, 100 * a.frac))

    plot(by_path, C, a.max_loss, a.delay_factor, os.path.join(a.dir, 'bench.png'))
    with open(os.path.join(a.dir, 'summary.json'), 'w') as f:
        json.dump(res, f, indent=2)
    print('\nwrote %s/summary.json and %s/bench.png' % (a.dir, a.dir))


if __name__ == '__main__':
    main()
