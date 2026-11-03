#!/usr/bin/env python3
# Receiver for traffic/udp_burst.py. Run it on the destination host first:
#   sudo scripts/inns.sh h22 taskset -c 0,1 python3 traffic/udp_sink.py --log data/r1.recv
# It stops on Ctrl-C / SIGTERM, after --duration seconds, or after --idle
# seconds with no packets (once the first one arrived).
#
# --log X.recv: key=value totals. "lost_inner" counts seqs missing below the
#   highest seq seen; compare "unique" with "sent" in the sender's .bsent for
#   the full loss. "sock_drops" is this socket's drop counter from
#   /proc/net/udp (packets that reached h22 but overflowed the receive buffer),
#   so they can be told apart from losses in the switches.
# X.rxb (written next to it): per burst "burst_id,received,first_rx_ns,
#   last_rx_ns,delay_mean_us,delay_max_us". The delay is rx - tx on
#   CLOCK_MONOTONIC, which all Mininet hosts share. Duplicates are ignored.
import argparse
import os
import signal
import socket
import struct
import sys
import time

HDR = struct.Struct('!IIQ')


class RxStats:
    def __init__(self):
        self.received = self.duplicates = self.reordered = self.short = 0
        self.max_seq = -1
        self.seen = set()
        self.bursts = {}    # bid -> [count, first_rx, last_rx, delay_sum, delay_max]

    def add(self, seq, bid, tx_ns, rx_ns):
        self.received += 1
        if seq in self.seen:
            self.duplicates += 1
            return
        self.seen.add(seq)
        if seq < self.max_seq:
            self.reordered += 1
        else:
            self.max_seq = seq
        d = rx_ns - tx_ns
        b = self.bursts.get(bid)
        if b is None:
            self.bursts[bid] = [1, rx_ns, rx_ns, d, d]
        else:
            b[0] += 1
            b[2] = rx_ns
            b[3] += d
            b[4] = max(b[4], d)

    def summary(self):
        unique = len(self.seen)
        return {
            'received': self.received, 'unique': unique, 'duplicates': self.duplicates,
            'reordered': self.reordered, 'short': self.short, 'max_seq': self.max_seq,
            'lost_inner': self.max_seq + 1 - unique, 'bursts_seen': len(self.bursts),
        }

    def burst_rows(self):
        return [(bid, b[0], b[1], b[2], b[3] / b[0] / 1e3, b[4] / 1e3)
                for bid, b in sorted(self.bursts.items())]


def sock_drops(port):
    """Drop counter of the UDP socket bound to `port` in this netns, or None."""
    try:
        with open('/proc/net/udp') as f:
            next(f)
            for line in f:
                cols = line.split()
                if int(cols[1].split(':')[1], 16) == port:
                    return int(cols[-1])
    except (OSError, ValueError, IndexError):
        pass
    return None


def _sigterm(signum, frame):
    raise KeyboardInterrupt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--bind', default='0.0.0.0')
    ap.add_argument('--port', type=int, default=9000)
    ap.add_argument('--duration', type=float, default=0, help='seconds, 0 = until signal')
    ap.add_argument('--idle', type=float, default=0,
                    help='stop after this many seconds without packets, 0 = never')
    ap.add_argument('--rcvbuf', type=int, default=4 << 20, help='SO_RCVBUF bytes')
    ap.add_argument('--log', help='key=value summary (.recv); per-burst table goes to .rxb')
    a = ap.parse_args()
    signal.signal(signal.SIGTERM, _sigterm)

    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, a.rcvbuf)
    sock.bind((a.bind, a.port))
    sock.settimeout(0.2)
    buf = bytearray(65536)
    rx = RxStats()
    t_start = time.monotonic_ns()
    end = t_start + a.duration * 1e9 if a.duration > 0 else None
    last_rx = None
    try:
        while True:
            try:
                n = sock.recv_into(buf)
            except socket.timeout:
                now = time.monotonic_ns()
                if end is not None and now >= end:
                    break
                if a.idle > 0 and last_rx is not None and now - last_rx >= a.idle * 1e9:
                    break
                continue
            last_rx = time.monotonic_ns()
            if n < HDR.size:
                rx.short += 1
                continue
            seq, bid, tx = HDR.unpack_from(buf, 0)
            rx.add(seq, bid, tx, last_rx)
            if end is not None and last_rx >= end:
                break
    except KeyboardInterrupt:
        pass

    s = rx.summary()
    s.update({'port': a.port, 'rcvbuf': sock.getsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF),
              'sock_drops': sock_drops(a.port), 't_start_mono_ns': t_start,
              't_end_mono_ns': time.monotonic_ns()})
    text = ''.join('%s=%s\n' % kv for kv in s.items())
    sys.stdout.write(text)
    if a.log:
        with open(a.log, 'w') as f:
            f.write(text)
        with open(os.path.splitext(a.log)[0] + '.rxb', 'w') as f:
            f.write('burst_id,received,first_rx_ns,last_rx_ns,delay_mean_us,delay_max_us\n')
            for r in rx.burst_rows():
                f.write('%d,%d,%d,%d,%.1f,%.1f\n' % r)


if __name__ == '__main__':
    main()
