#!/usr/bin/env python3
# On/off UDP background traffic h11 -> h22 from one persistent process, to fill
# s1's egress queue. No iperf3, no TCP control channel. Run the sink on h22
# first (traffic/udp_sink.py), then on h11:
#   sudo scripts/inns.sh h11 taskset -c 7 python3 traffic/udp_burst.py \
#       --duration 60 --on 0.3 --off 1.0 --dist exp --seed 1 \
#       --log data/r1.sched --summary data/r1.bsent
#
# The ON/OFF schedule is drawn up front from Random(seed): ON first, then OFF,
# each `mean` seconds (fixed) or max(min, Exp(mean)) (exp), the last ON cut at
# --duration. --off 0 gives one ON period over the whole duration (benchmark).
# Inside an ON period [s, e) packet i goes out at s + i/rate. All deadlines are
# absolute CLOCK_MONOTONIC ns (sleep short, spin the rest), so jitter does not
# accumulate. CLOCK_MONOTONIC is also bpf_ktime_get_ns, so the edges line up
# with ktime_ns in the collector CSV.
#
# Multi-flow mode (--flows N): N independent background flows in this one
# process, one socket each. Flow i alternates OFF ~ Exp(--off-mean) and ON ~
# lognormal(median --on-median, sigma --on-sigma) clipped to [--on-min, --on-max],
# with a rate ~ U(--rate-min, --rate-max) drawn per ON period, all from
# Random(seed * 1000 + i). analysis/fluid.py uses the same flow_schedule(), so a
# seed's predicted and real schedules are identical. "late" counts packets sent
# more than 1 ms after their deadline.
#
# Payload: !IIQ = seq, burst_id, tx_mono_ns, zero padded to --len bytes.
# --log: one row per edge, "t_mono_ns,state,planned_ns,burst_id,pkts".
#   t_mono_ns is when the edge happened, planned_ns when it was due, pkts the
#   packets sent in that burst (on OFF rows, 0 on ON rows). The first two
#   columns are the format check_csv.py and analyze.py read.
#   Multi-flow mode adds "flow,rate,n_on,bg_rate" (the edge's flow and rate,
#   flows on and their total rate after the edge); state is 1 while any flow is on.
# --summary: key=value totals, pacing and edge-error statistics.
import argparse
import math
import random
import signal
import socket
import struct
import sys
import time

S = 1_000_000_000
HDR = struct.Struct('!IIQ')
HDR_LEN = HDR.size


def make_schedule(rng, on, off, dist, min_s, duration):
    """ON periods as [(start_ns, end_ns)] relative to t0, within [0, duration]."""
    dur = round(duration * S)
    if off <= 0:
        return [(0, dur)] if dur > 0 else []

    def draw(mean):
        return mean if dist == 'fixed' else max(min_s, rng.expovariate(1.0 / mean))

    out, t = [], 0
    while t < dur:
        e = min(t + round(draw(on) * S), dur)
        out.append((t, e))
        t = e + round(draw(off) * S)
    return out


def flow_schedule(seed, flows, duration, on_med, on_sigma, on_min, on_max, off_mean, r_lo, r_hi):
    """[(start_s, end_s, rate_pps, flow)]: each flow alternates OFF ~ Exp(off_mean) and
    ON ~ lognormal(median on_med, sigma on_sigma) clipped to [on_min, on_max], with a
    rate ~ U(r_lo, r_hi) drawn per ON period. Flow i uses Random(seed * 1000 + i)."""
    out = []
    for i in range(flows):
        rng = random.Random(seed * 1000 + i)
        t = rng.expovariate(1.0 / off_mean)
        while t < duration:
            on = min(on_max, max(on_min, rng.lognormvariate(math.log(on_med), on_sigma)))
            rate = rng.uniform(r_lo, r_hi)
            e = min(t + on, duration)
            out.append((t, e, rate, i))
            t = e + rng.expovariate(1.0 / off_mean)
    return out


def build_events(sched):
    """Time-ordered events (ns from t0) for a flow_schedule():
    (t, 'on'|'off', flow, burst_id, rate, n_on_after, bg_rate_after) and
    (t, 'pkt', flow, burst_id). Burst ids follow start time; at equal times an
    ON edge comes before a packet, and a packet before an OFF edge."""
    order = sorted(range(len(sched)), key=lambda i: (sched[i][0], sched[i][3]))
    raw = []
    for bid, i in enumerate(order):
        s, e, rate, fl = sched[i]
        s_ns, e_ns = round(s * S), round(e * S)
        raw.append((s_ns, 0, fl, bid, rate))
        for k in range(n_packets(s_ns, e_ns, rate)):
            raw.append((s_ns + round(k * S / rate), 1, fl, bid, rate))
        raw.append((e_ns, 2, fl, bid, rate))
    raw.sort(key=lambda x: (x[0], x[1], x[2]))
    out, n_on, bg = [], 0, 0.0
    for t, kind, fl, bid, rate in raw:
        if kind == 1:
            out.append((t, 'pkt', fl, bid))
            continue
        n_on += 1 if kind == 0 else -1
        bg = round(bg + (rate if kind == 0 else -rate), 6) if n_on else 0.0
        out.append((t, 'on' if kind == 0 else 'off', fl, bid, rate, n_on, bg))
    return out


def n_packets(s, e, rate):
    """Number of i >= 0 with s + i/rate < e."""
    d = e - s
    return max(0, math.ceil(d * rate / S - 1e-9)) if d > 0 else 0


def pack_payload(seq, burst_id, tx_ns, length):
    buf = bytearray(max(length, HDR_LEN))
    HDR.pack_into(buf, 0, seq & 0xFFFFFFFF, burst_id & 0xFFFFFFFF, tx_ns)
    return bytes(buf)


def unpack_payload(b):
    return HDR.unpack_from(b, 0)


def pct(xs, p):
    """Nearest-rank percentile, None for an empty list."""
    if not xs:
        return None
    xs = sorted(xs)
    return xs[max(1, math.ceil(p / 100 * len(xs))) - 1]


def wait_until(deadline_ns):
    # time.sleep overshoots by ~100 us, so sleep short and spin the rest.
    left = deadline_ns - time.monotonic_ns()
    if left > 300_000:
        time.sleep((left - 200_000) / S)
    while time.monotonic_ns() < deadline_ns:
        pass


def _sigterm(signum, frame):
    raise KeyboardInterrupt


def write_summary(summary, path):
    text = ''.join('%s=%s\n' % kv for kv in summary.items())
    sys.stdout.write(text)
    if path:
        with open(path, 'w') as f:
            f.write(text)


def run_multi(a):
    sched = flow_schedule(a.seed, a.flows, a.duration, a.on_median, a.on_sigma, a.on_min,
                          a.on_max, a.off_mean, a.rate_min, a.rate_max)
    events = build_events(sched)
    socks = [socket.socket(socket.AF_INET, socket.SOCK_DGRAM) for _ in range(a.flows)]
    dst = (a.dst, a.port)
    buf = bytearray(max(a.len, HDR_LEN))
    log = open(a.log, 'w') if a.log else None
    if log:
        log.write('t_mono_ns,state,planned_ns,burst_id,pkts,flow,rate,n_on,bg_rate\n')

    sent = errors = late = seq = 0
    lateness, edge_err = [], []
    bursts = {}            # bid -> [t_on, n, first, last, rate, planned_s]
    within = measured = 0
    n_on_now = 0
    t0 = time.monotonic_ns() + 50_000_000
    try:
        for ev in events:
            dl = t0 + ev[0]
            wait_until(dl)
            now = time.monotonic_ns()
            if ev[1] == 'pkt':
                _, _, fl, bid = ev
                lateness.append(now - dl)
                if now - dl > 1_000_000:
                    late += 1
                HDR.pack_into(buf, 0, seq & 0xFFFFFFFF, bid, now)
                try:
                    socks[fl].sendto(buf, dst)
                    sent += 1
                    b = bursts[bid]
                    b[1] += 1
                    b[2] = now if b[2] is None else b[2]
                    b[3] = now
                except OSError:
                    errors += 1
                seq += 1
                continue
            _, kind, fl, bid, rate, n_on, bg = ev
            edge_err.append(now - dl)
            n_on_now = n_on
            if kind == 'on':
                bursts[bid] = [now, 0, None, None, rate, None]
                pkts = 0
            else:
                b = bursts[bid]
                pkts = b[1]
                if b[1] >= 2 and b[3] > b[2]:
                    measured += 1
                    within += abs((b[1] - 1) * S / (b[3] - b[2]) - rate) <= 0.02 * rate
            if log:
                log.write('%d,%d,%d,%d,%d,%d,%.1f,%d,%.1f\n' % (
                    now, 1 if n_on else 0, dl, bid, pkts, fl, rate, n_on, bg))
                log.flush()
        wait_until(t0 + round(a.duration * S))
    except KeyboardInterrupt:
        if n_on_now and log:
            now = time.monotonic_ns()
            log.write('%d,0,%d,-1,0,-1,0.0,0,0.0\n' % (now, now))
    if log:
        log.close()

    err_us = [abs(x) / 1e3 for x in edge_err]
    late_us = [x / 1e3 for x in lateness]
    ons = [e - s for s, e, _, _ in sched]
    r2 = lambda v: None if v is None else round(v, 2)
    write_summary({
        'mode': 'multi', 'dst': '%s:%d' % dst, 'len': len(buf), 'seed': a.seed,
        'flows': a.flows, 'rate_min': a.rate_min, 'rate_max': a.rate_max,
        'on_median': a.on_median, 'on_sigma': a.on_sigma, 'on_min': a.on_min, 'on_max': a.on_max,
        'off_mean': a.off_mean, 'duration_s': a.duration, 'bursts': len(sched),
        'sent': sent, 'send_errors': errors, 'late': late, 'last_seq': seq - 1,
        'lateness_us_p50': r2(pct(late_us, 50)), 'lateness_us_p99': r2(pct(late_us, 99)),
        'lateness_us_max': r2(max(late_us) if late_us else None),
        'edge_err_us_p50': r2(pct(err_us, 50)), 'edge_err_us_p99': r2(pct(err_us, 99)),
        'edge_err_us_max': r2(max(err_us) if err_us else None),
        'bursts_rate_within_2pct': within, 'bursts_rate_measured': measured,
        'on_s_median': round(pct(ons, 50), 4) if ons else None,
        'offered_bg_pps_mean': round(sum((e - s) * r for s, e, r, _ in sched) / a.duration, 1),
        't_start_mono_ns': t0,
    }, a.summary)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dst', default='10.0.2.22')
    ap.add_argument('--port', type=int, default=9000)
    ap.add_argument('--rate', type=float, default=1500.0, help='packets/s during ON')
    ap.add_argument('--len', type=int, default=1000, help='UDP payload bytes (>= %d)' % HDR_LEN)
    ap.add_argument('--on', type=float, default=0.3, help='ON seconds (mean if --dist exp)')
    ap.add_argument('--off', type=float, default=1.0,
                    help='OFF seconds (mean if --dist exp); 0 = always on')
    ap.add_argument('--dist', choices=('fixed', 'exp'), default='fixed')
    ap.add_argument('--min', type=float, default=0.05, help='floor for exp draws, seconds')
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--duration', type=float, default=30.0, help='total seconds')
    ap.add_argument('--log', help='edge CSV (.sched)')
    ap.add_argument('--summary', help='key=value summary (.bsent)')
    m = ap.add_argument_group('multi-flow mode')
    m.add_argument('--flows', type=int, default=0, help='number of flows; 0 = single-flow mode')
    m.add_argument('--rate-min', type=float, default=90.0, help='per-ON rate draw, pkt/s')
    m.add_argument('--rate-max', type=float, default=300.0)
    m.add_argument('--on-median', type=float, default=0.1, help='lognormal ON median, s')
    m.add_argument('--on-sigma', type=float, default=1.0, help='lognormal ON sigma')
    m.add_argument('--on-min', type=float, default=0.01, help='ON clip, s')
    m.add_argument('--on-max', type=float, default=2.0)
    m.add_argument('--off-mean', type=float, default=0.5, help='exponential OFF mean, s')
    a = ap.parse_args()
    signal.signal(signal.SIGTERM, _sigterm)
    if a.flows > 0:
        run_multi(a)
        return

    sched = make_schedule(random.Random(a.seed), a.on, a.off, a.dist, a.min, a.duration)
    period = S / a.rate
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    dst = (a.dst, a.port)
    buf = bytearray(max(a.len, HDR_LEN))

    log = open(a.log, 'w') if a.log else None
    if log:
        log.write('t_mono_ns,state,planned_ns,burst_id,pkts\n')

    def edge(t, state, planned, bid, pkts=0):
        if log:
            log.write('%d,%d,%d,%d,%d\n' % (t, state, planned, bid, pkts))
            log.flush()

    sent = errors = late = seq = 0
    edge_err = []           # |actual - planned| per edge, ns
    achieved = []           # pps from first to last packet, bursts with >= 2 packets
    on_planned, on_actual = [], []
    t0 = time.monotonic_ns() + 50_000_000   # 50 ms to settle before the first edge
    bid, in_on, n_b = 0, False, 0
    try:
        for bid, (s, e) in enumerate(sched):
            wait_until(t0 + s)
            t_on = time.monotonic_ns()
            edge(t_on, 1, t0 + s, bid)
            edge_err.append(t_on - (t0 + s))
            in_on, n_b, first, last = True, 0, None, None
            for i in range(n_packets(s, e, a.rate)):
                dl = t0 + s + round(i * period)
                wait_until(dl)
                now = time.monotonic_ns()
                if now - dl > period:
                    late += 1
                HDR.pack_into(buf, 0, seq & 0xFFFFFFFF, bid, now)
                try:
                    sock.sendto(buf, dst)
                    sent += 1
                    n_b += 1
                    first = now if first is None else first
                    last = now
                except OSError:
                    errors += 1
                seq += 1
            wait_until(t0 + e)
            t_off = time.monotonic_ns()
            edge(t_off, 0, t0 + e, bid, n_b)
            in_on = False
            edge_err.append(t_off - (t0 + e))
            on_planned.append((e - s) / S)
            on_actual.append((t_off - t_on) / S)
            if n_b >= 2 and last > first:
                achieved.append((n_b - 1) * S / (last - first))
        wait_until(t0 + round(a.duration * S))
    except KeyboardInterrupt:
        if in_on:
            now = time.monotonic_ns()
            edge(now, 0, now, bid, n_b)
    if log:
        log.close()

    err_us = [abs(x) / 1e3 for x in edge_err]
    r2 = lambda v: None if v is None else round(v, 2)
    summary = {
        'dst': '%s:%d' % dst, 'rate_target': a.rate, 'len': len(buf),
        'dist': a.dist, 'on': a.on, 'off': a.off, 'min': a.min, 'seed': a.seed,
        'duration_s': a.duration, 'bursts': len(on_actual),
        'sent': sent, 'send_errors': errors, 'late': late, 'last_seq': seq - 1,
        'edge_err_us_p50': r2(pct(err_us, 50)), 'edge_err_us_p99': r2(pct(err_us, 99)),
        'edge_err_us_max': r2(max(err_us) if err_us else None),
        'achieved_pps_min': r2(min(achieved) if achieved else None),
        'achieved_pps_p50': r2(pct(achieved, 50)),
        'achieved_pps_max': r2(max(achieved) if achieved else None),
        'bursts_rate_within_2pct': sum(abs(x - a.rate) <= 0.02 * a.rate for x in achieved),
        'bursts_rate_measured': len(achieved),
        'on_s_planned_mean': round(sum(on_planned) / len(on_planned), 4) if on_planned else None,
        'on_s_actual_mean': round(sum(on_actual) / len(on_actual), 4) if on_actual else None,
        't_start_mono_ns': t0,
    }
    text = ''.join('%s=%s\n' % kv for kv in summary.items())
    sys.stdout.write(text)
    if a.summary:
        with open(a.summary, 'w') as f:
            f.write(text)


if __name__ == '__main__':
    main()
