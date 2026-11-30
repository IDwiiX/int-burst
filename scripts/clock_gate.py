#!/usr/bin/env python3
# Milestone 5, Amendment 3 (data/m5-prereg.md): BMv2 stamps packets with
# CLOCK_REALTIME, everything else with CLOCK_MONOTONIC, and the scorer assumes
# one offset between them per run. This watches realtime - monotonic.
#
#   scripts/clock_gate.py gate --out data/<campaign>-clockgate-<time> [--seconds 600]
#       Before a campaign (scripts/m4_campaign.sh runs it). Refuses at once
#       unless both time syncs are paused (systemd-timesyncd not active,
#       hv_utils.timesync_implicit N); then samples once per second and fails at
#       the first change between consecutive samples larger than 1 ms. Exit 0
#       PASS, 1 FAIL. Writes <out>.tsv (the samples) and <out>.txt (the verdict).
#   scripts/clock_gate.py log FILE
#       During a run (scripts/gen_dataset.sh): one sample per second into FILE
#       until SIGTERM.
#   scripts/clock_gate.py summary FILE
#       The .run fields: clock_samples, clock_changes (> 1 ms), clock_max_change_ms.
#
# Each sample reads the realtime clock between two monotonic reads and takes
# their midpoint (width_ns: the time between them). Standard library only.
import argparse
import os
import signal
import subprocess
import sys
import time

LIMIT_NS = 1_000_000
HEADER = 'wall\tmono_s\toffset_ns\twidth_ns'
# Overridable for tests/test_clock_gate.py only.
IMPLICIT = os.environ.get('CLOCK_GATE_IMPLICIT', '/sys/module/hv_utils/parameters/timesync_implicit')
SYSTEMCTL = os.environ.get('CLOCK_GATE_SYSTEMCTL', 'systemctl')


def sample():
    m1 = time.clock_gettime_ns(time.CLOCK_MONOTONIC)
    r = time.clock_gettime_ns(time.CLOCK_REALTIME)
    m2 = time.clock_gettime_ns(time.CLOCK_MONOTONIC)
    wall = time.strftime('%Y-%m-%dT%H:%M:%S', time.localtime(r / 1e9)) + '.%03d' % (r // 1_000_000 % 1000)
    return wall, m1 / 1e9, r - (m1 + m2) // 2, m2 - m1


def changes(offsets, limit_ns):
    """(index of the later sample, change in ns) for every change between
    consecutive samples larger than limit_ns in size."""
    return [(i, offsets[i] - offsets[i - 1]) for i in range(1, len(offsets))
            if abs(offsets[i] - offsets[i - 1]) > limit_ns]


def summary(rows, limit_ns=LIMIT_NS):
    off = [r[2] for r in rows]
    d = [abs(off[i] - off[i - 1]) for i in range(1, len(off))]
    return {'clock_samples': len(rows), 'clock_changes': len(changes(off, limit_ns)),
            'clock_max_change_ms': round(max(d) / 1e6, 3) if d else 0.0}


def sync_state():
    """systemd-timesyncd's unit state and the Hyper-V implicit time sync."""
    try:
        ts = subprocess.run([SYSTEMCTL, 'is-active', 'systemd-timesyncd'], capture_output=True, text=True,
                            timeout=10).stdout.strip() or 'unknown'
    except (OSError, subprocess.TimeoutExpired):
        ts = 'unknown'
    try:
        with open(IMPLICIT) as f:
            hv = f.read().strip()
    except FileNotFoundError:
        hv = 'absent'
    return {'systemd-timesyncd': ts, 'hv_utils.timesync_implicit': hv}


def paused(state):
    return (state['systemd-timesyncd'] not in ('active', 'activating', 'reloading', 'unknown')
            and state['hv_utils.timesync_implicit'] in ('N', 'absent'))


def fmt_state(state):
    return ' '.join('%s=%s' % kv for kv in state.items())


def watch(sample_fn, n, limit_ns, sleep, on_row=None):
    """Up to n samples, sleep() between them; stops at the first change over
    limit_ns. Returns (rows, None) or (rows, (index, change in ns))."""
    rows = []
    for i in range(n):
        if i:
            sleep()
        rows.append(sample_fn())
        if on_row:
            on_row(rows[-1])
        if i and abs(rows[-1][2] - rows[-2][2]) > limit_ns:
            return rows, (i, rows[-1][2] - rows[-2][2])
    return rows, None


def ticker(interval):
    """sleep() that keeps a fixed period on the monotonic clock."""
    nxt = [time.monotonic()]

    def sleep():
        nxt[0] += interval
        time.sleep(max(0.0, nxt[0] - time.monotonic()))
    return sleep


def row_line(r):
    return '%s\t%.6f\t%d\t%d\n' % r


def gate(a):
    limit_ns = int(round(a.limit_ms * 1e6))
    before = sync_state()
    lines = []
    with open(a.out + '.tsv', 'w', buffering=1) as tsv:
        tsv.write(HEADER + '\n')
        if not paused(before):
            rows, bad, after, why = [], None, before, 'time sync is not paused'
        else:
            n = int(round(a.seconds / a.interval)) + 1
            rows, bad = watch(sample, n, limit_ns, ticker(a.interval), lambda r: tsv.write(row_line(r)))
            after = sync_state()
            why = ('a change of %+.3f ms between %s and %s' % (bad[1] / 1e6, rows[bad[0] - 1][0], rows[bad[0]][0])
                   if bad else None if paused(after) else 'time sync was resumed during the gate')
    ok = why is None
    s = summary(rows, limit_ns)
    lines += ['clock gate: %s' % ('PASS' if ok else 'FAIL')]
    if why:
        lines += ['reason: %s' % why]
    lines += ['asked: %g s at one sample per %g s, limit %.3f ms' % (a.seconds, a.interval, a.limit_ms),
              'samples: %d%s' % (len(rows), ', %s to %s' % (rows[0][0], rows[-1][0]) if rows else ''),
              'changes above the limit: %d; largest change between samples: %.3f ms' % (
                  s['clock_changes'], s['clock_max_change_ms']),
              'largest read width: %s' % ('%.1f us' % (max(r[3] for r in rows) / 1e3) if rows else '-'),
              'time sync before: %s' % fmt_state(before), 'time sync after: %s' % fmt_state(after)]
    with open(a.out + '.txt', 'w') as f:
        f.write('\n'.join(lines) + '\n')
    print('\n'.join(lines), file=sys.stderr if not ok else sys.stdout)
    return 0 if ok else 1


def log(a):
    stop = []
    signal.signal(signal.SIGTERM, lambda *_: stop.append(1))
    signal.signal(signal.SIGINT, lambda *_: stop.append(1))
    sleep = ticker(a.interval)
    with open(a.file, 'w', buffering=1) as f:
        f.write(HEADER + '\n')
        while not stop:
            f.write(row_line(sample()))
            sleep()
    return 0


def read_rows(path):
    with open(path) as f:
        lines = f.read().splitlines()[1:]
    return [(p[0], float(p[1]), int(p[2]), int(p[3])) for p in (line.split('\t') for line in lines) if len(p) == 4]


def summarize(a):
    try:
        s = summary(read_rows(a.file), int(round(a.limit_ms * 1e6)))
    except (OSError, ValueError):
        s = dict.fromkeys(('clock_samples', 'clock_changes', 'clock_max_change_ms'), 'unknown')
    print('\n'.join('%s=%s' % kv for kv in s.items()))
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest='cmd', required=True)
    g = sub.add_parser('gate')
    g.add_argument('--out', required=True, help='writes OUT.tsv and OUT.txt')
    g.add_argument('--seconds', type=float, default=600.0)
    g.add_argument('--interval', type=float, default=1.0)
    g.add_argument('--limit-ms', type=float, default=LIMIT_NS / 1e6)
    lg = sub.add_parser('log')
    lg.add_argument('file')
    lg.add_argument('--interval', type=float, default=1.0)
    sm = sub.add_parser('summary')
    sm.add_argument('file')
    sm.add_argument('--limit-ms', type=float, default=LIMIT_NS / 1e6)
    a = ap.parse_args()
    return {'gate': gate, 'log': log, 'summary': summarize}[a.cmd](a)


if __name__ == '__main__':
    sys.exit(main())
