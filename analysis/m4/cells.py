#!/usr/bin/env python3
# Milestone 4, Phase 5: one run -> what every cell of the 2 x 2 needs (SPEC.md,
# "Signals and predictors", "Clocks and scoring" and the dated note "Phase 5
# details the pre-registration left open").
#   .venv/bin/python analysis/m4/cells.py data/cal-fifo-100      # prints a summary
#
# A run is one transport (fifo or prio) and gives two cells: the queue-side
# signal and the arrival-side signal, both carried by the same probes.
#   queue-side    W as each probe reports it, and the matching delay
#                 fifo: the probe's own deq_qdepth / deq_timedelta
#                 prio: last_data_qdepth / last_data_qtime
#   arrival-side  virtual backlog V and the arrival rate, from consecutive
#                 received probes' arr_cnt and ingress_ts
# Milestone 5 adds a third signal, used in fifo only (cell "FA-egress"):
#   egress        the same two, Ve and rate_e, from the arrival counter at each
#                 probe's egress and the egress times. The changed program
#                 reports that counter (arr_cnt + arr_since); for a recording
#                 without the field it is interpolated from the readings at
#                 ingress (egress_counter).
# Samples are the probes sent, in send order (2 ms nominal). A probe that did
# not arrive holds the previous sample's values, raises no alarm and is not a
# training row.
#
# Time: ms on the collector clock since the first probe was sent. An alarm is
# sent at its probe's send_ns and is in hand at the collector's receive time.
# Bursts and onsets come from truth.py on s1's clock and are moved to the
# collector clock with either end of the offset bounds: 'lo' puts the deadlines
# earliest (the pessimistic end), 'hi' latest.
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, '..'))
sys.path.insert(0, os.path.join(HERE, '..', 'ml'))
from check_csv import read_kv  # noqa: E402
from features import _lagged, _slope  # noqa: E402  (Milestone 3's column builders)
from hops import read_hops  # noqa: E402
from telemetry_lag import alarm_episodes, lag_report, lag_score  # noqa: E402
from truth import U32, matched_pairs, mode_of, offset_bounds, switch_times, truth  # noqa: E402

import pandas as pd  # noqa: E402

Q = 20                      # burst threshold, packets (truth.py)
SERVICE_PPS = 250.0         # what the data is served at: SHAPE_RATE - PROBE_RATE
DEPTH = 64
BOUNDS = ('lo', 'hi')
HORIZONS = (5, 10, 25)      # samples
EPISODE_GAP_MS = 100.0
MIN_DT_S = 1e-4             # two probes stamped closer than 0.1 ms at s1's ingress
ONSET_TOL_MS = 20.0

LAGS = 20
ALPHAS = (0.1, 0.2, 0.5)
SLOPE_W = (5, 10, 20)
ROLL_W = (10, 50)
SINCE_CAP = 1000
SIDES = ('queue', 'arrival')
SIGNALS = {'queue': ('W', 'delay'), 'arrival': ('V', 'rate'), 'egress': ('Ve', 'rate_e')}


def s1_rows(csv):
    """s1's v2 hop rows of a collector CSV, one per received probe, in send order."""
    df = read_hops(csv)
    return (df[(df['hop_index'] == 0) & (df['version'] == 2)].sort_values('probe_seq')
            .drop_duplicates('probe_seq').reset_index(drop=True))


def virtual_backlog(arr_cnt, ingress_us):
    """(V, rate) per received probe. V starts at 0 and between consecutive
    received probes V <- clip(V + arrivals - 250 pkt/s x dt, 0, 64); rate =
    arrivals / dt in pkt/s (0 at the first probe). arr_cnt is a u32 counter."""
    arr = np.asarray(arr_cnt, dtype=np.int64)
    ing = np.asarray(ingress_us, dtype=np.int64)
    a = (np.diff(arr) % U32).astype(float)
    dt = np.maximum(np.diff(ing) / 1e6, MIN_DT_S)
    step = (a - SERVICE_PPS * dt).tolist()
    v, V = 0.0, [0.0]
    for s in step:
        v = min(max(v + s, 0.0), float(DEPTH))
        V.append(v)
    return np.array(V), np.concatenate(([0.0], a / dt))


def egress_counter(arr_cnt, ingress_us, egress_us, arr_since=None):
    """The arrival counter at each received probe's egress, counted from the
    first probe's ingress reading. arr_since (the changed program's field: data
    arrivals between the probe's ingress and its egress): arr_cnt + arr_since.
    Without it: the readings (ingress time, arr_cnt) of all received probes,
    interpolated linearly at the egress time and rounded to the nearest
    integer; after the last reading its value is held."""
    arr = np.concatenate(([0], np.cumsum(np.diff(np.asarray(arr_cnt, dtype=np.int64)) % U32)))
    if arr_since is not None:
        return arr + np.asarray(arr_since, dtype=np.int64)
    ing = np.asarray(ingress_us, dtype=np.int64)
    last = np.concatenate((np.diff(ing) > 0, [True]))      # of probes sharing a stamp, the later reading
    return np.rint(np.interp(np.asarray(egress_us, dtype=float), ing[last], arr[last])).astype(np.int64)


def fill(values, seq, n):
    """Values of the received probes (at their seq) -> all n samples; a missing
    probe holds the previous value, the ones before the first received its value."""
    seq = np.asarray(seq)
    pos = np.full(n, -1)
    pos[seq] = np.arange(len(seq))
    pos = np.maximum.accumulate(pos)
    return np.asarray(values, dtype=float)[np.maximum(pos, 0)]


def prepare(g, n_sent, period_ms, bsent_t0_ns=None, egress_from=None):
    """s1's hop rows of one run -> signals, labels and times. Arrays named
    *_s have one entry per sample (probe sent); the others are noted.
    egress_from: 'read' takes the egress counter from the arr_since column,
    'interp' interpolates it; None reads it if the column is there and
    complete, and interpolates otherwise."""
    seq = g['probe_seq'].to_numpy(dtype=np.int64)
    keep = seq < n_sent
    if not keep.all():
        g, seq = g[keep].reset_index(drop=True), seq[keep]
    mode = mode_of(g)
    tr = truth(g, mode)
    off = dict(zip(BOUNDS, offset_bounds(g)))
    eg, ing, _ = switch_times(g)
    has_field = 'arr_since' in g.columns and not g['arr_since'].isna().any()
    if egress_from is None:
        egress_from = 'read' if has_field else 'interp'
    if egress_from == 'read' and not has_field:
        raise ValueError('no arr_since column: this run was not recorded with the changed program')
    send_ns = g['send_ns'].to_numpy(dtype=np.int64)
    t0 = int(send_ns[0]) - int(seq[0]) * int(round(period_ms * 1e6))    # when sample 0 was sent
    recv = np.zeros(n_sent, dtype=bool)
    recv[seq] = True
    send_s = np.full(n_sent, np.nan)
    send_s[seq] = (send_ns - t0) / 1e6
    lag_s = np.full(n_sent, np.nan)
    lag_s[seq] = (g['ktime_ns'].to_numpy(dtype=np.int64) - send_ns) / 1e6

    if mode == 'fifo':
        W, delay = g['qdepth'].to_numpy(dtype=float), g['qtime_us'].to_numpy(dtype=float) / 1e3
    else:
        W = g['last_data_qdepth'].to_numpy(dtype=float)
        delay = g['last_data_qtime_us'].to_numpy(dtype=float) / 1e3
    V, rate = virtual_backlog(g['arr_cnt'], ing)
    ce = egress_counter(g['arr_cnt'], ing, eg, g['arr_since'].to_numpy(dtype=np.int64) if egress_from == 'read' else None)
    Ve, rate_e = virtual_backlog(np.maximum.accumulate(ce), eg)
    sig = {k: fill(v, seq, n_sent) for k, v in (('W', W), ('delay', delay), ('V', V), ('rate', rate),
                                                ('Ve', Ve), ('rate_e', rate_e))}

    to_ms = lambda us, b: (1000.0 * np.asarray(us, dtype=float) + off[b] - t0) / 1e6
    onsets = {b: to_ms(tr['onsets_us'], b) for b in BOUNDS}
    ends = {b: to_ms(tr['ends_us'], b) for b in BOUNDS}
    in_burst = {}
    for b in BOUNDS:
        i = np.searchsorted(onsets[b], send_s, side='right') - 1        # NaN sorts last: no burst
        inside = (i >= 0) & (send_s < ends[b][np.maximum(i, 0)]) if len(onsets[b]) else np.zeros(n_sent, bool)
        in_burst[b] = inside & recv
    out = {'mode': mode, 'n': n_sent, 'period_ms': period_ms, 'recv_s': recv, 'send_s': send_s,
           'lag_s': lag_s, 'sig': sig, 'onsets_ms': onsets, 'ends_ms': ends, 'in_burst_s': in_burst,
           'egress_from': egress_from, 'offset_ns': off, 't0_ns': t0, 'minutes': n_sent * period_ms / 60000.0,
           'bursts': len(tr['onsets_us'])}
    if bsent_t0_ns is not None:
        # Onsets on time since the background sender's start, with the midpoint
        # of the offset bounds: what the calibration matched across transports.
        mid = (off['lo'] + off['hi']) // 2
        out['onsets_bg_ms'] = (1000.0 * tr['onsets_us'].astype(float) + mid - bsent_t0_ns) / 1e6
    return out


def load_run(prefix, egress_from=None):
    """One recorded run (data/m4-fifo-103 ...) -> prepare()."""
    run, sent, bsent = (read_kv(prefix + e) for e in ('.run', '.sent', '.bsent'))
    r = prepare(s1_rows(prefix + '.csv'), int(sent['sent']), 1000.0 / float(sent['rate_target']),
                int(bsent['t_start_mono_ns']), egress_from)
    if r['mode'] != run['mode']:
        raise ValueError('%s: recorded as %s but the probes took the %s lane' % (prefix, run['mode'], r['mode']))
    return dict(r, name=prefix, seed=int(run['seed']))


# ---- features -------------------------------------------------------------

def _block(x, name):
    """Milestone 3's columns for one signal: lags, EWMAs and their slopes,
    least-squares slopes, rolling mean / std / max. 35 columns."""
    x = np.asarray(x, dtype=float)
    s = pd.Series(x)
    cols = _lagged(x, LAGS)
    names = ['%s_lag%d' % (name, j) for j in range(LAGS)]
    for a in ALPHAS:
        e = s.ewm(alpha=a, adjust=False).mean().to_numpy()
        cols += [e, np.diff(e, prepend=e[0])]
        names += ['%s_ewma_a%g' % (name, a), '%s_ewma_a%g_slope' % (name, a)]
    cols += [_slope(x, w) for w in SLOPE_W]
    names += ['%s_slope_%d' % (name, w) for w in SLOPE_W]
    for w in ROLL_W:
        r = s.rolling(w, min_periods=1)
        cols += [r.mean().to_numpy(), r.std(ddof=0).to_numpy(), r.max().to_numpy()]
        names += ['%s_roll_%s_%d' % (name, f, w) for f in ('mean', 'std', 'max')]
    return cols, names


def _since(x, name):
    """Samples since x was last >= Q (0 while it is), capped."""
    t = np.arange(len(x))
    last = np.maximum.accumulate(np.where(np.asarray(x) >= Q, t, -1))
    return [np.where(last >= 0, np.minimum(t - last, SINCE_CAP), SINCE_CAP)], ['%s_since_Q' % name]


def feature_names(side):
    """side: 'queue', 'arrival', 'egress', or 'rate' (the ablation: arrival
    rate alone)."""
    z = np.zeros(2)
    return features({'W': z, 'delay': z, 'V': z, 'rate': z, 'Ve': z, 'rate_e': z}, side)[1]


def features(sig, side):
    """(X, names): one row per sample, built from samples <= t only."""
    if side == 'rate':
        cols, names = _block(sig['rate'], 'rate')
    else:
        level, other = SIGNALS[side]
        cols, names = _block(sig[level], level)
        for c, n in (_since(sig[level], level), _block(sig[other], other)):
            cols, names = cols + c, names + n
    return np.column_stack(cols).astype(np.float32), names


def target(run, h, bound='lo'):
    """y per sample: an onset within (send time, send time + h samples]. False
    where the probe did not arrive."""
    on, send = run['onsets_ms'][bound], run['send_s']
    y = np.zeros(run['n'], dtype=bool)
    if len(on):
        nxt = np.searchsorted(on, send, side='right')
        ok = run['recv_s'] & (nxt < len(on))
        y[ok] = on[nxt[ok]] - send[ok] <= h * run['period_ms']
    return y


# ---- baselines ------------------------------------------------------------

def ewma_forecast(x, h, alpha):
    """(forecast h samples ahead, rising) for EWMA+slope: e + h x slope, slope > 0."""
    e = pd.Series(np.asarray(x, dtype=float)).ewm(alpha=alpha, adjust=False).mean().to_numpy()
    s = np.diff(e, prepend=e[0])
    return e + h * s, s > 0


def holt_forecast(x, h, alpha, beta):
    """(forecast h samples ahead, rising) for Holt's linear method."""
    from analyze import holt
    level, trend = holt(x, alpha, beta)
    return level + h * trend, trend > 0


# ---- scoring --------------------------------------------------------------

def score(run, alarm_s, h, bound, required=(0,)):
    """lag_score() counts for a boolean alarm series over the samples, in ms.
    Alarms of probes that did not arrive or were sent inside a burst (as placed
    with this bound) do not count. required: leads after lag, in ms, for which
    the in-time counts are kept (0 = strictly before the onset)."""
    at = np.flatnonzero(np.asarray(alarm_s, dtype=bool) & run['recv_s'] & ~run['in_burst_s'][bound])
    sent = run['send_s'][at]
    c = lag_score(sent, run['lag_s'][at], run['onsets_ms'][bound], h * run['period_ms'], required)
    return dict(c, episodes=alarm_episodes(sent, EPISODE_GAP_MS), minutes=run['minutes'])


def report(counts):
    """Pooled metrics of score() counts over runs: lag_report() in ms plus
    alarm samples and alarm episodes per minute."""
    r = lag_report(counts, unit_ms=1.0)
    minutes = sum(c['minutes'] for c in counts)
    r['alarms_per_min'] = r['alarms'] / minutes
    r['episodes'] = sum(c['episodes'] for c in counts)
    r['episodes_per_min'] = r['episodes'] / minutes
    r['minutes'] = minutes
    return r


def lag_f1(counts):
    """Pooled lag-adjusted F1 alone (what thresholds are chosen on); -1 if undefined."""
    alarms, bursts = sum(c['alarms'] for c in counts), sum(c['bursts'] for c in counts)
    if not alarms or not bursts:
        return -1.0
    p = sum(c['alarms_in_time'][0] for c in counts) / alarms
    r = sum(c['bursts_in_time'][0] for c in counts) / bursts
    return 0.0 if p + r == 0 else 2 * p * r / (p + r)


def warnable(run, h, bound):
    """(bursts for which some received probe was sent in [onset - h samples,
    onset), outside a burst, and was in hand before the onset; bursts). The
    ceiling of the lag-adjusted recall: what no predictor can exceed."""
    ok = run['recv_s'] & ~run['in_burst_s'][bound]
    sent, hand = run['send_s'][ok], run['send_s'][ok] + run['lag_s'][ok]
    n = 0
    for o in run['onsets_ms'][bound]:
        w = (sent >= o - h * run['period_ms']) & (sent < o)
        n += bool(np.any(hand[w] < o))
    return n, len(run['onsets_ms'][bound])


# ---- onsets across transports ---------------------------------------------

def onset_shift(fifo_run, prio_run, tol_ms=ONSET_TOL_MS):
    """Matched onsets of a seed's two runs (one to one within tol, on time since
    the background sender's start): (prio - fifo per pair in ms, pairs)."""
    f, p = fifo_run['onsets_bg_ms'], prio_run['onsets_bg_ms']
    pairs = matched_pairs(f, p, tol_ms)
    return np.array([p[j] - f[i] for i, j in pairs]), pairs


if __name__ == '__main__':
    for prefix in sys.argv[1:]:
        r = load_run(prefix)
        print('%s: %s, %d samples, %d received, %d bursts; offset bounds %.3f ms apart' % (
            prefix, r['mode'], r['n'], int(r['recv_s'].sum()), r['bursts'],
            (r['offset_ns']['hi'] - r['offset_ns']['lo']) / 1e6))
        for k, v in r['sig'].items():
            print('  %-5s mean %8.2f  max %8.1f' % (k, v.mean(), v.max()))
        print('  lag (receive - send) median %.3f ms, p99 %.3f ms; sent inside a burst: %.1f%% (lo), %.1f%% (hi)' % (
            np.nanmedian(r['lag_s']), np.nanpercentile(r['lag_s'], 99),
            100 * r['in_burst_s']['lo'].mean(), 100 * r['in_burst_s']['hi'].mean()))
        for h in HORIZONS:
            print('  h=%d: %d positive rows' % (h, int((target(r, h) & ~r['in_burst_s']['lo']).sum())))
