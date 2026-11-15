#!/usr/bin/env python3
# Milestone 4, Phase 3: acceptance checks on the two calibration trials, one
# per transport, same seed (SPEC.md, "Data").
#   .venv/bin/python analysis/m4/calibrate.py data/cal-fifo-100 data/cal-prio-100
#       [--out data/m4-calibration] [--window 6]
# Writes <out>.json and <out>.png and exits 1 if a check fails.
#
# Checks (PASS/FAIL):
#   mode          .run says fifo / prio, the register read back matches, and so
#                 do the flags in the hops
#   probe lane    prio: probes' own queueing delay has a median under 1 ms
#                 while the backlog is >= 20
#   arrivals      packets counted by arr_cnt between the first and last probe
#                 within 5% of what the background sender's log schedules there
#   burst count   ground-truth bursts within +-15% between the modes (relative
#                 to the fifo count)
#   onsets        >= 85% of onsets (of the larger count) matched one to one
#                 across modes within 20 ms, on time since the background
#                 sender's start
#   recording     0 ring-buffer failures, check_csv pass (the Milestone 2
#                 probe-loss rules), and in prio 0 probes dropped at s1's queue
# Reported without a verdict: send-to-sink delay (min, median, p99), the clock
# offset bounds, and how last_data_qtime follows the backlog: per queued packet
# it should be 1 / the data's service rate, against the backlog the packet met
# when it arrived (the plot shows it against the backlog at its departure).
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, '..'))
from check_csv import read_kv  # noqa: E402
from hops import read_hops  # noqa: E402
from truth import (GRID_US, Q, U32, match_onsets, matched_pairs, mode_of, offset_bounds,  # noqa: E402
                   switch_times, truth)

TOL_MS, MIN_MATCH, MAX_COUNT_DIFF, MAX_RATE_ERR, MAX_PROBE_MS = 20.0, 0.85, 0.15, 0.05, 1.0
MODES = ('fifo', 'prio')
FRESH_US = 20000                # a last_data register read within 20 ms of its write
BLUE, ORANGE, GRID, INK, MUTED = '#2a78d6', '#eb6834', '#e1e0d9', '#0b0b0b', '#898781'


def scheduled_packets(sched, ta_ns, tb_ns):
    """Packets the background sender schedules in [ta, tb]: its edge log gives
    the total rate from each edge on (bg_rate, pkt/s; 0 before the first edge)."""
    t = sched['t_mono_ns'].to_numpy(dtype=float)
    rate = sched['bg_rate'].to_numpy(dtype=float)
    lo = np.clip(t, ta_ns, tb_ns)
    hi = np.clip(np.append(t[1:], tb_ns), ta_ns, tb_ns)
    return float(np.sum(rate * (hi - lo)) / 1e9)


def slope_through_origin(x, y):
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    return float(np.sum(x * y) / np.sum(x * x)) if np.sum(x * x) > 0 else None


def count_diff(n_fifo, n_prio):
    """Burst-count difference relative to the fifo count."""
    return abs(n_prio - n_fifo) / n_fifo if n_fifo else (0.0 if n_prio == 0 else float('inf'))


def match_share(a_ms, b_ms, tol_ms):
    """(pairs matched within tol, share of the larger onset count)."""
    n = match_onsets(a_ms, b_ms, tol_ms)
    big = max(len(a_ms), len(b_ms))
    return n, (n / big if big else 1.0)


def onset_differences(fifo_ms, prio_ms, tol_ms):
    """Matched onsets: fifo - prio (median, min, max); and the onsets left without a partner."""
    pairs = matched_pairs(fifo_ms, prio_ms, tol_ms)
    d = [float(fifo_ms[i] - prio_ms[j]) for i, j in pairs]
    used_f, used_p = {i for i, _ in pairs}, {j for _, j in pairs}
    return {'matched_fifo_minus_prio_ms': ({'median': float(np.median(d)), 'min': min(d), 'max': max(d)}
                                           if d else None),
            'unmatched_fifo_ms': [float(x) for i, x in enumerate(fifo_ms) if i not in used_f],
            'unmatched_prio_ms': [float(x) for j, x in enumerate(prio_ms) if j not in used_p]}


def backlog_at(grid_us, W, t_us):
    """W at the grid point at or before each time (clipped to the grid's ends)."""
    return W[np.clip((np.asarray(t_us) - grid_us[0]) // GRID_US, 0, len(W) - 1)]


def pct(x, q):
    return float(np.percentile(x, q))


def load_run(prefix):
    missing = [e for e in ('.csv', '.run', '.meta', '.bsent', '.sched') if not os.path.exists(prefix + e)]
    if missing:
        sys.exit('%s: no %s file; did scripts/gen_dataset.sh finish this trial?'
                 % (prefix, ', '.join(missing)))
    run, meta, bsent = read_kv(prefix + '.run'), read_kv(prefix + '.meta'), read_kv(prefix + '.bsent')
    df = read_hops(prefix + '.csv')
    g = (df[(df['hop_index'] == 0) & (df['version'] == 2)].sort_values('probe_seq')
         .drop_duplicates('probe_seq').reset_index(drop=True))
    if not len(g):
        sys.exit('%s.csv: no v2 hop-0 rows' % prefix)
    tr = truth(g)
    eg, ing, ld = switch_times(g)
    lo, hi = offset_bounds(g)
    mid = (lo + hi) // 2
    t0 = int(bsent['t_start_mono_ns'])                      # background sender's start
    rel_s = lambda us: (1000.0 * np.asarray(us, dtype=float) + mid - t0) / 1e9
    w_at_probe = backlog_at(tr['grid_us'], tr['W'], eg)
    own_ms = g['qtime_us'].to_numpy(dtype=float) / 1e3
    delay_ms = (g['ktime_ns'].to_numpy(dtype=np.int64) - g['send_ns'].to_numpy(dtype=np.int64)) / 1e6

    arr = g['arr_cnt'].to_numpy(dtype=np.int64)
    counted = int((arr[-1] - arr[0]) % U32)
    sched = pd.read_csv(prefix + '.sched')
    scheduled = scheduled_packets(sched, 1000 * ing[0] + mid, 1000 * ing[-1] + mid)

    mu = float(run['shape_rate']) - (float(run['probe_rate']) if tr['mode'] == 'prio' else 0.0)
    ld_q = g['last_data_qdepth'].to_numpy(dtype=float)
    ld_ms = g['last_data_qtime_us'].to_numpy(dtype=float) / 1e3
    fresh = ((eg - ld) < FRESH_US) & (ld_q > 0)
    # A packet's delay is set by the backlog it met when it arrived, one delay
    # before it left; the depth the register holds is the one it left behind.
    w_arr = backlog_at(tr['grid_us'], tr['W'], ld - g['last_data_qtime_us'].to_numpy(dtype=np.int64)
                       ).astype(float)
    ints = lambda k: int(run[k]) if run.get(k, '').isdigit() else None
    return {
        'prefix': prefix, 'run': run, 'meta': meta, 'truth': tr, 'mode_flags': mode_of(g),
        't_grid_s': rel_s(tr['grid_us']), 't_probe_s': rel_s(eg), 'onsets_ms': 1e3 * rel_s(tr['onsets_us']),
        'ld_ms': ld_ms, 'mu': mu,
        'stats': {
            'mode': run.get('mode'), 'probe_prio_readback': run.get('probe_prio_readback'),
            'queue_cmds': run.get('queue_cmds'), 'probes': len(g),
            'bursts': len(tr['onsets_us']), 'time_in_burst': float(tr['in_burst'].mean()),
            'backlog_max': int(tr['W'].max()),
            'own_qtime_ms_median': float(np.median(own_ms)),
            'own_qtime_ms_median_backlog_ge_Q': (float(np.median(own_ms[w_at_probe >= Q]))
                                                 if (w_at_probe >= Q).any() else None),
            'probes_with_backlog_ge_Q': int((w_at_probe >= Q).sum()),
            'send_to_sink_ms': {'min': float(delay_ms.min()), 'median': float(np.median(delay_ms)),
                                'p99': pct(delay_ms, 99)},
            'offset_ns': {'lo': lo, 'hi': hi, 'width_ms': (hi - lo) / 1e6},
            'arrivals_counted': counted, 'arrivals_scheduled': scheduled,
            'arrival_rate_error': counted / scheduled - 1 if scheduled else None,
            'arrival_rate_pps': counted * 1e6 / float(ing[-1] - ing[0]),
            's1_data_in': ints('s1_data_in'), 'bg_sent': int(bsent['sent']),
            's1_data_queue_drops': ints('s1_data_queue_drops'),
            's1_probe_queue_drops': ints('s1_probe_queue_drops'),
            'rb_fail': int(meta['rb_fail']), 'check_csv': run.get('check_csv'),
            'data_service_pps': mu,
            'last_data_qtime_ms_per_packet': slope_through_origin(ld_q[fresh], ld_ms[fresh]),
            'expected_ms_per_packet': 1000.0 / mu,
            'last_data_qtime_corr': (float(np.corrcoef(ld_q[fresh], ld_ms[fresh])[0, 1])
                                     if fresh.sum() > 2 else None),
            'last_data_qtime_ms_per_packet_at_arrival': slope_through_origin(w_arr[fresh], ld_ms[fresh]),
            'last_data_qtime_corr_at_arrival': (float(np.corrcoef(w_arr[fresh], ld_ms[fresh])[0, 1])
                                                if fresh.sum() > 2 else None),
        }}


def evaluate(f, p):
    """[(check, ok, detail)] for the fifo run f and the prio run p."""
    fs, ps = f['stats'], p['stats']
    out = []
    ok = lambda r, mode, back: (r['stats']['mode'] == mode and r['mode_flags'] == mode
                                and r['stats']['probe_prio_readback'] == back)
    out.append(('mode', ok(f, 'fifo', '0') and ok(p, 'prio', '1'),
                'fifo run: mode=%s readback=%s flags=%s; prio run: mode=%s readback=%s flags=%s' % (
                    fs['mode'], fs['probe_prio_readback'], f['mode_flags'],
                    ps['mode'], ps['probe_prio_readback'], p['mode_flags'])))
    med = ps['own_qtime_ms_median_backlog_ge_Q']
    out.append(('probe lane', med is not None and med < MAX_PROBE_MS,
                'prio: probes\' own delay median %s ms over %d probes with backlog >= %d (limit %g); '
                'fifo: %s ms' % ('%.3f' % med if med is not None else 'n/a', ps['probes_with_backlog_ge_Q'],
                                 Q, MAX_PROBE_MS,
                                 '%.1f' % fs['own_qtime_ms_median_backlog_ge_Q']
                                 if fs['own_qtime_ms_median_backlog_ge_Q'] is not None else 'n/a')))
    errs = [r['stats']['arrival_rate_error'] for r in (f, p)]
    out.append(('arrivals', all(e is not None and abs(e) <= MAX_RATE_ERR for e in errs),
                'arr_cnt vs sender log: fifo %d vs %.0f (%+.1f%%), prio %d vs %.0f (%+.1f%%); limit 5%%' % (
                    fs['arrivals_counted'], fs['arrivals_scheduled'], 100 * errs[0],
                    ps['arrivals_counted'], ps['arrivals_scheduled'], 100 * errs[1])))
    d = count_diff(fs['bursts'], ps['bursts'])
    counts_ok = d <= MAX_COUNT_DIFF
    out.append(('burst count', counts_ok, 'fifo %d, prio %d: %.1f%% apart (limit 15%%)'
                % (fs['bursts'], ps['bursts'], 100 * d)))
    n, share = match_share(f['onsets_ms'], p['onsets_ms'], TOL_MS)
    out.append(('onsets', share >= MIN_MATCH, '%d of %d matched within %g ms = %.0f%% (limit 85%%)'
                % (n, max(fs['bursts'], ps['bursts']), TOL_MS, 100 * share)))
    rec = (fs['rb_fail'] == 0 and ps['rb_fail'] == 0 and fs['check_csv'] == 'pass'
           and ps['check_csv'] == 'pass' and ps['s1_probe_queue_drops'] == 0)
    out.append(('recording', rec, 'rb_fail fifo %d prio %d; check_csv fifo %s prio %s; '
                'prio probe-queue drops at s1: %s' % (fs['rb_fail'], ps['rb_fail'], fs['check_csv'],
                                                      ps['check_csv'], ps['s1_probe_queue_drops'])))
    return out, dict(onset_differences(f['onsets_ms'], p['onsets_ms'], TOL_MS),
                     matched=n, match_share=share, count_diff=d,
                     counts_pass_onsets_fail=bool(counts_ok and share < MIN_MATCH))


def plot(f, p, path, window):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    start = (f['onsets_ms'][0] / 1e3 - 1.0) if len(f['onsets_ms']) else 2.0
    fig, axes = plt.subplots(4, 1, figsize=(9, 8.6), sharex=True)
    for row, r in enumerate((f, p)):
        tr, mode = r['truth'], r['truth']['mode']
        a, b = axes[2 * row], axes[2 * row + 1]
        a.plot(r['t_grid_s'], tr['W'], color=BLUE, lw=1.6, drawstyle='steps-post')
        a.axhline(Q, color=MUTED, lw=0.8, ls='--')
        a.text(start + window, Q, ' Q = %d' % Q, va='center', ha='left', fontsize=8, color=MUTED)
        on = r['onsets_ms'] / 1e3
        on = on[(on >= start) & (on <= start + window)]
        a.plot(on, np.full(len(on), 68.0), 'v', color=INK, ms=5)
        a.set_ylim(-1, 72)
        a.set_ylabel('backlog (packets)', fontsize=8)
        a.set_title('%s: backlog of the queue that holds data (ground truth); triangles = burst onsets'
                    % mode, fontsize=9, loc='left', color=INK)
        b.plot(r['t_probe_s'], r['ld_ms'], color=BLUE, lw=1.6, label='last_data_qtime read by the probes')
        b.plot(r['t_grid_s'], 1000.0 * tr['W'] / r['mu'], color=ORANGE, lw=1.2, drawstyle='steps-post',
               label='backlog / %d pkt/s' % r['mu'])
        b.set_ylabel('data delay (ms)', fontsize=8)
        b.set_title('%s: delay of the last data packet out, against the delay the backlog implies'
                    % mode, fontsize=9, loc='left', color=INK)
        b.set_ylim(top=1.3 * max(float(np.max(r['ld_ms'])), 1000.0 * tr['W'].max() / r['mu'], 1.0))
        b.legend(fontsize=8, frameon=False, loc='upper right', ncol=2)     # in the headroom
        for ax in (a, b):
            ax.grid(color=GRID, lw=0.8)
            ax.set_axisbelow(True)
            ax.spines[['top', 'right']].set_visible(False)
            ax.tick_params(labelsize=8, colors=INK)
    axes[0].set_xlim(start, start + window)
    axes[-1].set_xlabel('time since the background sender started (s)', fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('fifo', help='run prefix of the fifo trial, e.g. data/cal-fifo-100')
    ap.add_argument('prio', help='run prefix of the prio trial')
    ap.add_argument('--out', default='data/m4-calibration')
    ap.add_argument('--window', type=float, default=6.0, help='seconds shown in the plot')
    a = ap.parse_args()

    f, p = load_run(a.fifo), load_run(a.prio)
    checks, extra = evaluate(f, p)
    for name, ok, detail in checks:
        print('%-4s %-12s %s' % ('PASS' if ok else 'FAIL', name, detail))
    print()
    for r in (f, p):
        s = r['stats']
        d, o = s['send_to_sink_ms'], s['offset_ns']
        print('%s (%s, seed %s):' % (r['prefix'], s['mode'], r['run'].get('seed')))
        print('  queue commands: %s' % s['queue_cmds'])
        print('  %d bursts, %.1f%% of the time in burst, backlog max %d'
              % (s['bursts'], 100 * s['time_in_burst'], s['backlog_max']))
        print('  send-to-sink delay: min %.3f ms, median %.3f ms, p99 %.3f ms' % (d['min'], d['median'], d['p99']))
        print('  probes\' own queueing delay: median %.3f ms' % s['own_qtime_ms_median'])
        print('  clock offset s1 -> collector: between the bounds there are %.3f ms' % o['width_ms'])
        print('  arrival rate from arr_cnt: %.1f pkt/s; s1 counted %s data packets in, sender sent %d; '
              'queue drops: data %s, probes %s' % (s['arrival_rate_pps'], s['s1_data_in'], s['bg_sent'],
                                                   s['s1_data_queue_drops'], s['s1_probe_queue_drops']))
        if s['last_data_qtime_ms_per_packet'] is not None:
            cor = lambda k: '%.3f' % s[k] if s[k] is not None else 'n/a'
            print('  last_data_qtime per queued packet (1/%d pkt/s = %.2f ms): %.2f ms against the backlog '
                  'the packet met on arrival (correlation %s), %.2f ms against the backlog it left behind (%s)'
                  % (s['data_service_pps'], s['expected_ms_per_packet'],
                     s['last_data_qtime_ms_per_packet_at_arrival'], cor('last_data_qtime_corr_at_arrival'),
                     s['last_data_qtime_ms_per_packet'], cor('last_data_qtime_corr')))
    md = extra['matched_fifo_minus_prio_ms']
    if md:
        print('matched onsets, fifo - prio: median %+.1f ms (%+.1f to %+.1f)' % (md['median'], md['min'], md['max']))
    for mode in MODES:
        if extra['unmatched_%s_ms' % mode]:
            print('unmatched %s onsets at %s s' % (mode, ', '.join(
                '%.3f' % (x / 1e3) for x in extra['unmatched_%s_ms' % mode])))
    plot(f, p, a.out + '.png', a.window)
    res = {'fifo': f['stats'], 'prio': p['stats'], 'cross': extra,
           'checks': [{'check': n, 'pass': bool(ok), 'detail': d} for n, ok, d in checks],
           'limits': {'onset_tolerance_ms': TOL_MS, 'min_onset_match': MIN_MATCH,
                      'max_burst_count_diff': MAX_COUNT_DIFF, 'max_arrival_rate_error': MAX_RATE_ERR,
                      'max_probe_delay_ms': MAX_PROBE_MS}}
    with open(a.out + '.json', 'w') as fh:
        json.dump(res, fh, indent=1)
    print('\nwrote %s.json and %s.png' % (a.out, a.out))
    failed = [n for n, ok, _ in checks if not ok]
    if extra['counts_pass_onsets_fail']:
        print('STOP: the burst counts agree but the onsets do not line up in time; look at the plot.')
    if failed:
        print('FAILED: %s' % ', '.join(failed))
        sys.exit(1)
    print('all checks pass')


if __name__ == '__main__':
    main()
