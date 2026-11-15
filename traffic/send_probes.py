#!/usr/bin/env python3
# INT probe sender, run on h1:
#   sudo scripts/inns.sh h1 python3 traffic/send_probes.py --duration 30 --log data/r1.sent
# Payload v2, big-endian: shim {u16 count = 0, u16 version = 2}, u32 seq,
# u64 send time (CLOCK_MONOTONIC, ns). The switches append 32-byte hop records.
# Mininet hosts share one kernel clock and the collector stamps arrivals with
# the same clock (bpf_ktime_get_ns), so receive time - send time is the
# probe's one-way delay.
import argparse
import socket
import struct
import time

INT_VERSION = 2


def probe_payload(seq, send_ns):
    return struct.pack('!HHIQ', 0, INT_VERSION, seq, send_ns)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dst', default='10.0.2.2')
    ap.add_argument('--port', type=int, default=5000)
    ap.add_argument('--rate', type=float, default=1000.0, help='probes per second')
    ap.add_argument('--duration', type=float, default=30.0, help='seconds')
    ap.add_argument('--count', type=int, help='number of probes, overrides --duration')
    ap.add_argument('--log', help='write a key=value summary here')
    a = ap.parse_args()

    n = a.count if a.count is not None else int(a.rate * a.duration)
    period = 1.0 / a.rate
    # Unconnected socket on purpose: in XDP pass mode h2 answers with ICMP port
    # unreachable, and a connected socket would turn that into ECONNREFUSED.
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    dst = (a.dst, a.port)

    sent = errors = late = 0
    seq = 0
    t0_mono = time.monotonic_ns()
    start = time.perf_counter()
    try:
        for seq in range(n):
            # Absolute deadlines so jitter does not accumulate. time.sleep
            # overshoots by ~100 us, so sleep short and spin the rest.
            deadline = start + seq * period
            left = deadline - time.perf_counter()
            if left > 0.0003:
                time.sleep(left - 0.0002)
            while time.perf_counter() < deadline:
                pass
            if time.perf_counter() - deadline > period:
                late += 1
            try:
                sock.sendto(probe_payload(seq, time.monotonic_ns()), dst)
                sent += 1
            except OSError:
                errors += 1
    except KeyboardInterrupt:
        pass
    elapsed = time.perf_counter() - start

    summary = {
        'dst': '%s:%d' % dst,
        'rate_target': a.rate,
        'sent': sent,
        'send_errors': errors,
        'late': late,
        'last_seq': sent + errors - 1,
        'elapsed_s': round(elapsed, 3),
        'rate_achieved': round(sent / elapsed, 1) if elapsed > 0 else 0,
        't_start_mono_ns': t0_mono,
    }
    text = ''.join('%s=%s\n' % kv for kv in summary.items())
    print(text, end='')
    if a.log:
        with open(a.log, 'w') as f:
            f.write(text)


if __name__ == '__main__':
    main()
