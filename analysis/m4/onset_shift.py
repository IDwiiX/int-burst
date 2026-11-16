#!/usr/bin/env python3
# Milestone 4 diagnostic (SPEC.md, note "H1 must also hold with the fifo onsets
# moved later"): why do the fifo onsets come a little before the prio ones?
# It changes nothing, whatever it shows.
#   .venv/bin/python analysis/m4/onset_shift.py [data/cal-fifo-100 data/cal-prio-100]
#       [--out data/m4-onset-shift.json] [--window-ms 20]
# Onsets of the two runs are matched as in the calibration (one to one within
# 20 ms, on time since the background sender's start, midpoint of the clock
# offset bounds). Per matched onset: shift = prio onset - fifo onset, and the
# ramp slope = data arrival rate above 250 pkt/s over the window before the
# onset, from arr_cnt (mean of the two runs).
# Two explanations:
#   count    the fifo backlog counts about one packet more (the queued probes),
#            so it crosses Q earlier by 1 packet / slope: shift x slope is about
#            the same number of packets at every onset, and the shift is long
#            on slow ramps
#   update   the prio backlog is only written when a data packet leaves, once
#            per 4 ms: the shift stays under about 4 ms whatever the slope
# Each is fitted with its one free number (packets for count, ms for update)
# and the residuals are compared.
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import cells as C  # noqa: E402
from truth import U32, mode_of, switch_times, truth  # noqa: E402

UPDATE_MS = 1000.0 / C.SERVICE_PPS          # 4 ms between data departures in prio


def slopes(g, window_ms):
    """Per onset of a run: data arrival rate above 250 pkt/s over the window
    before the onset (s1's clock, arrivals from arr_cnt at the probes' ingress)."""
    tr = truth(g, mode_of(g))
    _, ing, _ = switch_times(g)
    arr = np.concatenate(([0], np.cumsum(np.diff(g['arr_cnt'].to_numpy(dtype=np.int64)) % U32))).astype(float)
    at = lambda t: np.interp(t, ing.astype(float), arr)
    on = tr['onsets_us'].astype(float)
    return (at(on) - at(on - 1000.0 * window_ms)) / (window_ms / 1000.0) - C.SERVICE_PPS


def explain(shift_ms, slope_pps):
    """Fit both explanations to matched onsets with a rising ramp.
    count:  shift = c / slope   (c packets), least squares in c
    update: shift = d           (d ms)"""
    shift, slope = np.asarray(shift_ms, dtype=float), np.asarray(slope_pps, dtype=float)
    inv = 1000.0 / slope                                    # ms per packet
    c = float(np.sum(shift * inv) / np.sum(inv * inv))
    d = float(np.mean(shift))
    rms = lambda r: float(np.sqrt(np.mean(r * r)))
    prod = shift * slope / 1000.0                           # packets
    rank = lambda x: np.argsort(np.argsort(x)).astype(float)
    return {
        'onsets': int(len(shift)),
        'shift_ms': {'median': float(np.median(shift)), 'min': float(shift.min()), 'max': float(shift.max())},
        'slope_pps': {'median': float(np.median(slope)), 'min': float(slope.min()), 'max': float(slope.max())},
        'shift_x_slope_packets': {'median': float(np.median(prod)), 'p25': float(np.percentile(prod, 25)),
                                  'p75': float(np.percentile(prod, 75))},
        'share_shift_0_to_update_interval': float(np.mean((shift >= 0) & (shift <= UPDATE_MS))),
        'share_abs_shift_under_update_interval': float(np.mean(np.abs(shift) <= UPDATE_MS)),
        'rank_correlation_shift_vs_ms_per_packet': (float(np.corrcoef(rank(shift), rank(inv))[0, 1])
                                                    if len(shift) > 2 else None),
        'count': {'packets': c, 'residual_rms_ms': rms(shift - c * inv)},
        'update': {'ms': d, 'residual_rms_ms': rms(shift - d)},
        'no_shift': {'residual_rms_ms': rms(shift)}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('fifo', nargs='?', default='data/cal-fifo-100')
    ap.add_argument('prio', nargs='?', default='data/cal-prio-100')
    ap.add_argument('--out', default='data/m4-onset-shift.json')
    ap.add_argument('--window-ms', type=float, default=20.0)
    a = ap.parse_args()

    f, p = C.load_run(a.fifo), C.load_run(a.prio)
    shift, pairs = C.onset_shift(f, p)
    sf, sp = slopes(C.s1_rows(a.fifo + '.csv'), a.window_ms), slopes(C.s1_rows(a.prio + '.csv'), a.window_ms)
    slope = np.array([(sf[i] + sp[j]) / 2.0 for i, j in pairs])
    rising = slope > 0
    res = dict(explain(shift[rising], slope[rising]), fifo=a.fifo, prio=a.prio, window_ms=a.window_ms,
               matched=len(pairs), onsets_fifo=len(f['onsets_bg_ms']), onsets_prio=len(p['onsets_bg_ms']),
               not_rising=int((~rising).sum()),
               pairs=[{'t_s': round(float(f['onsets_bg_ms'][i]) / 1e3, 3), 'shift_ms': round(float(s), 3),
                       'slope_pps': round(float(k), 1)} for (i, _), s, k in zip(pairs, shift, slope)])
    with open(a.out, 'w') as fh:
        json.dump(res, fh, indent=1)

    print('%d of %d (fifo) and %d (prio) onsets matched; %d on a rising ramp (slope over the %g ms before the onset)'
          % (len(pairs), res['onsets_fifo'], res['onsets_prio'], res['onsets'], a.window_ms))
    s, k, x = res['shift_ms'], res['slope_pps'], res['shift_x_slope_packets']
    print('shift prio - fifo: median %+.1f ms (%+.1f to %+.1f); slope: median %.0f pkt/s above 250 (%.0f to %.0f)'
          % (s['median'], s['min'], s['max'], k['median'], k['min'], k['max']))
    print('shift x slope: median %.2f packets (quartiles %.2f to %.2f)' % (x['median'], x['p25'], x['p75']))
    print('shift within 0..%g ms: %.0f%% of the onsets; |shift| <= %g ms: %.0f%%; rank correlation of the shift '
          'with 1/slope: %s' % (UPDATE_MS, 100 * res['share_shift_0_to_update_interval'], UPDATE_MS,
                                100 * res['share_abs_shift_under_update_interval'],
                                '%.2f' % res['rank_correlation_shift_vs_ms_per_packet']
                                if res['rank_correlation_shift_vs_ms_per_packet'] is not None else 'n/a'))
    print('residual RMS: count (%.2f packets / slope) %.2f ms; update (constant %.2f ms) %.2f ms; no shift %.2f ms'
          % (res['count']['packets'], res['count']['residual_rms_ms'], res['update']['ms'],
             res['update']['residual_rms_ms'], res['no_shift']['residual_rms_ms']))
    print('wrote %s' % a.out)


if __name__ == '__main__':
    main()
