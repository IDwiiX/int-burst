#!/usr/bin/env python3
# On/off background traffic h11 -> h22 with iperf3, to fill s1's egress queue.
# Needs "iperf3 -s" running on h22 first. Run on h11:
#   sudo scripts/inns.sh h11 python3 traffic/burst.py --duration 35 --log data/r1.sched
#
# iperf3 -t only takes whole seconds, so each ON period is "-n bytes" at a
# fixed "-b" rate: on_seconds * rate / 8 bytes. Each run also pays iperf3's
# control-connection setup (a few ms), which lands in the OFF gap.
# The log has one "t_mono_ns,state" row per edge (1 = iperf3 started,
# 0 = it exited). CLOCK_MONOTONIC is the clock bpf_ktime_get_ns uses, so
# these line up with ktime_ns in the collector CSV.
import argparse
import random
import subprocess
import time

UNITS = {'': 1, 'K': 1e3, 'M': 1e6, 'G': 1e9}


def parse_rate(s):
    s = s.strip().upper()
    unit = s[-1] if s[-1] in UNITS else ''
    return float(s[:-1] if unit else s) * UNITS[unit]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dst', default='10.0.2.22')
    ap.add_argument('--port', type=int, default=5201)
    ap.add_argument('--proto', choices=('udp', 'tcp'), default='udp')
    ap.add_argument('--rate', default='12M', help='iperf3 -b, bits/s (12M at 1000 B = 1500 pps)')
    ap.add_argument('--len', type=int, default=1000, help='iperf3 -l, bytes per write/datagram')
    ap.add_argument('--on', type=float, default=0.3, help='ON seconds (mean if --dist exp)')
    ap.add_argument('--off', type=float, default=1.0, help='OFF seconds (mean if --dist exp)')
    ap.add_argument('--dist', choices=('fixed', 'exp'), default='fixed')
    ap.add_argument('--min', type=float, default=0.05, help='floor for exp draws, seconds')
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--duration', type=float, default=30.0, help='total seconds')
    ap.add_argument('--log', help='schedule CSV')
    a = ap.parse_args()

    rng = random.Random(a.seed)
    rate = parse_rate(a.rate)

    def draw(mean):
        return mean if a.dist == 'fixed' else max(a.min, rng.expovariate(1.0 / mean))

    log = open(a.log, 'w') if a.log else None
    if log:
        log.write('t_mono_ns,state\n')

    def edge(state):
        if log:
            log.write('%d,%d\n' % (time.monotonic_ns(), state))
            log.flush()

    end = time.monotonic() + a.duration
    bursts = failed = 0
    try:
        while time.monotonic() < end:
            nbytes = max(a.len, int(draw(a.on) * rate / 8))
            cmd = ['iperf3', '-c', a.dst, '-p', str(a.port), '-b', str(int(rate)),
                   '-l', str(a.len), '-n', str(nbytes)]
            if a.proto == 'udp':
                cmd.append('-u')
            edge(1)
            r = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
            edge(0)
            bursts += 1
            if r.returncode != 0:
                failed += 1
                print('iperf3 failed: %s' % r.stderr.strip())
            time.sleep(max(0.0, min(draw(a.off), end - time.monotonic())))
    except KeyboardInterrupt:
        edge(0)
    print('bursts=%d failed=%d' % (bursts, failed))


if __name__ == '__main__':
    main()
