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
# Payload: !IIQ = seq, burst_id, tx_mono_ns, zero padded to --len bytes.
# --log: one row per edge, "t_mono_ns,state,planned_ns,burst_id,pkts".
#   t_mono_ns is when the edge happened, planned_ns when it was due, pkts the
#   packets sent in that burst (on OFF rows, 0 on ON rows). The first two
#   columns are the format check_csv.py and analyze.py read.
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
    a = ap.parse_args()
    signal.signal(signal.SIGTERM, _sigterm)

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
