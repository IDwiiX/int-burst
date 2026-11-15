#!/usr/bin/env python3
# Timed offline check of p4/int_burst.p4 with real queueing, no root and no
# Mininet: BMv2's --packet-in mode takes packets over a nanomsg socket, so this
# script can send them on a schedule. One switch ("s1", out port 3), queues set
# by control/shape_queue.sh itself and counters read by control/s1_state.sh
# (the scripts the testbed uses), probes at 500 pkt/s for 1.2 s and one
# data burst of 550 pkt/s from 0.30 to 0.45 s. The backlog then grows at
# 550 - 250 = 300 pkt/s to about 45 packets in both modes.
#   fifo  queue 0 at 750 pkt/s holds probes and data
#   prio  queue 0 at 250 pkt/s holds data; probes take queue 1, unlimited
# This is a real-time test: run it on an otherwise idle machine. If BMv2 or the
# sender is starved of CPU the switch stalls and most checks fail together
# (seen with six busy loops running, and once right after the ML tests).
# Run from the repo root:  ~/p4dev-python-venv/bin/python tests/p4_timed.py
import os
import statistics
import struct
import subprocess
import sys
import tempfile
import threading
import time

import pynng

JSON = os.path.abspath('build/int_burst.json')
THRIFT = 9191
HOP = struct.Struct('!BBHIIIIHHII')
FIELDS = ('swid', 'flags', 'qdepth', 'qtime', 'egress_ts', 'ingress_ts', 'arr_cnt',
          'last_data_qdepth', 'spare', 'last_data_qtime', 'last_data_ts')
PROBE_PPS, DATA_PPS, T_ON, T_OFF, DUR = 500.0, 550.0, 0.30, 0.45, 1.2
DRAIN = 250.0                      # SHAPE_RATE - PROBE_RATE
SHAPE_RATE, DEPTH = 750, 64
EXPECT = {   # what shape_queue.sh must send, and the register value it must read back
    'fifo': (['set_queue_depth 64 3 0', 'set_queue_depth 64 3 1', 'set_queue_rate 750 3 0',
              'set_queue_rate 750 3 1', 'register_write MyIngress.probe_prio 0 0'], '0'),
    'prio': (['set_queue_depth 64 3 0', 'set_queue_depth 64 3 1', 'set_queue_rate 250 3 0',
              'set_queue_rate 0 3 1', 'register_write MyIngress.probe_prio 0 1'], '1'),
}


def cli(cmds):
    return subprocess.run(['scripts/sswitch_cli.sh', '--thrift-port', str(THRIFT)], input=cmds,
                          text=True, check=True, stdout=subprocess.PIPE).stdout


def script(path, *args, **env):
    env = dict(os.environ, THRIFT=str(THRIFT), **env)
    return subprocess.run([path] + list(args), env=env, text=True, check=True,
                          stdout=subprocess.PIPE).stdout.strip().split('\n')


def frame(dport, payload):
    eth = bytes.fromhex('080000000100' '080000000101' '0800')
    ip = struct.pack('!BBHHHBBHII', 0x45, 0, 28 + len(payload), 0, 0, 64, 17, 0,
                     0x0a000101, 0x0a000202)
    return eth + ip + struct.pack('!HHHH', 40000, dport, 8 + len(payload), 0) + payload


def run(mode):
    """One trial -> (per-probe hop lists in send order, state read by the scripts,
    number of probes back)."""
    addr = 'ipc://' + os.path.join(tempfile.mkdtemp(prefix='p4timed-'), 'bm.ipc')
    sw = subprocess.Popen(['simple_switch', '--packet-in', addr, '--thrift-port', str(THRIFT),
                           '--device-id', '7', JSON, '--', '--priority-queues', '2'],
                          stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        time.sleep(1.5)
        cli('table_set_default MyEgress.swid MyEgress.add_hop 1\n'
            'table_add MyIngress.ipv4_lpm MyIngress.ipv4_forward 10.0.2.0/24 => 08:00:00:00:02:00 3\n')
        shape = script('control/shape_queue.sh', str(SHAPE_RATE), str(DEPTH), MODE=mode,
                       PROBE_RATE='%d' % PROBE_PPS)
        ev = [(i / PROBE_PPS, 5000, i) for i in range(int(DUR * PROBE_PPS))]
        ev += [(T_ON + i / DATA_PPS, 6000, i) for i in range(int((T_OFF - T_ON) * DATA_PPS))]
        ev.sort()
        sock = pynng.Pair0(dial=addr, recv_timeout=200)
        time.sleep(0.5)
        hops, stop = {}, threading.Event()

        def rx():
            while not stop.is_set():
                try:
                    m = sock.recv()
                except pynng.Timeout:
                    continue
                typ, _, n = struct.unpack('iii', m[:12])
                d = m[12:12 + n]
                if typ == 4 and struct.unpack('!H', d[36:38])[0] == 5000:
                    count, version, seq = struct.unpack('!HHI', d[42:50])
                    if version == 2 and count == 1:
                        hops[seq] = HOP.unpack(d[58:90])

        th = threading.Thread(target=rx)
        th.start()
        t0 = time.perf_counter()
        for t, dport, seq in ev:
            while time.perf_counter() - t0 < t:
                pass
            pl = (struct.pack('!HHIQ', 0, 2, seq, time.monotonic_ns()) if dport == 5000
                  else struct.pack('!I', seq) + b'x' * 60)
            f = frame(dport, pl)
            sock.send(struct.pack('iii', 3, 1, len(f)) + f)      # 3 = packet in, port 1
        time.sleep(1.0)
        stop.set()
        th.join()
        sock.close()
        state = {'cmds': [x[5:] for x in shape if x.startswith('cmd: ')],
                 'readback': [x.split('=')[1] for x in shape if x.startswith('probe_prio=')],
                 'mode': script('control/s1_state.sh', 'mode'),
                 'counters': dict(x.split('=') for x in script('control/s1_state.sh', 'counters'))}
    finally:
        sw.terminate()
        sw.wait()
    rows = [hops[s] for s in sorted(hops)]
    return {name: [r[i] for r in rows] for i, name in enumerate(FIELDS)}, state, len(hops)


def virtual_backlog(arr_cnt, ingress_ts_us):
    """Backlog rebuilt from arrivals alone: add the arrivals between two probes,
    drain at 250 pkt/s, clip to [0, 64]. (Milestone 4's arrival-side signal.)"""
    v = [0.0] * len(arr_cnt)
    for i in range(1, len(v)):
        dt = (ingress_ts_us[i] - ingress_ts_us[i - 1]) / 1e6
        v[i] = min(64.0, max(0.0, v[i - 1] + (arr_cnt[i] - arr_cnt[i - 1]) - DRAIN * dt))
    return v


class Checks:
    def __init__(self):
        self.ok = True

    def __call__(self, cond, what):
        print('%s  %s' % ('ok  ' if cond else 'FAIL', what))
        self.ok = self.ok and bool(cond)


def main():
    check = Checks()
    n_probes, n_data = int(DUR * PROBE_PPS), int((T_OFF - T_ON) * DATA_PPS)
    peak = (DATA_PPS - DRAIN) * (T_OFF - T_ON)          # 45 packets
    res = {}
    for mode in ('fifo', 'prio'):
        h, state, got = run(mode)
        res[mode] = h
        cmds, back = EXPECT[mode]
        check(state['cmds'] == cmds, '%s: shape_queue.sh sent %s' % (mode, '; '.join(state['cmds'])))
        check(state['readback'] == [back] and state['mode'] == [back],
              '%s: probe_prio reads back as %s (shape_queue.sh and s1_state.sh)' % (mode, back))
        # The backlog as each mode's ground truth reads it (SPEC.md).
        w = h['qdepth'] if mode == 'fifo' else h['last_data_qdepth']
        v = virtual_backlog(h['arr_cnt'], h['ingress_ts'])
        mid = [i for i, c in enumerate(h['arr_cnt']) if 10 <= c <= n_data - 10]
        a, b = mid[0], mid[-1]
        rate = (h['arr_cnt'][b] - h['arr_cnt'][a]) * 1e6 / (h['ingress_ts'][b] - h['ingress_ts'][a])
        err = sum(abs(x - y) for x, y in zip(v, w)) / len(w)
        print('%s: %d probes back; backlog peak %d; virtual backlog peak %.1f; arrival rate '
              '%.0f pkt/s; own qtime median %.3f ms max %.1f ms; last_data_qtime max %.1f ms'
              % (mode, got, max(w), max(v), rate, statistics.median(h['qtime']) / 1e3,
                 max(h['qtime']) / 1e3, max(h['last_data_qtime']) / 1e3))
        check(got == n_probes, '%s: all %d probes come back with one hop' % (mode, n_probes))
        check(state['counters'] == {'data_in': str(n_data), 'probe_in': str(n_probes),
                                    'data_out': str(n_data), 'probe_out': str(n_probes)},
              '%s: s1_state.sh counters show no queue drops: %s' % (mode, state['counters']))
        check(all(x == (mode == 'prio') for x in h['flags']), '%s: flags = %d on every probe'
              % (mode, mode == 'prio'))
        check(abs(max(w) - peak) <= 6, '%s: backlog peaks at %d, expected about %.0f'
              % (mode, max(w), peak))
        check(abs(rate - DATA_PPS) <= 0.05 * DATA_PPS,
              '%s: rate from arr_cnt %.0f pkt/s within 5%% of %.0f' % (mode, rate, DATA_PPS))
        check(abs(max(v) - max(w)) <= 6 and err <= 3,
              '%s: virtual backlog tracks the queue (peak %.1f vs %d, mean abs error %.2f)'
              % (mode, max(v), max(w), err))

    f, p = res['fifo'], res['prio']
    check(40e3 <= max(f['qtime']) <= 80e3,
          'fifo: probes ride the queue, own delay up to %.1f ms (about 45/750 s = 60 ms)'
          % (max(f['qtime']) / 1e3))
    check(f['qdepth'][-1] == 0 and f['last_data_qdepth'][-1] >= 20,
          'fifo: last_data_qdepth goes stale once data stops leaving (ends at %d, queue at %d)'
          % (f['last_data_qdepth'][-1], f['qdepth'][-1]))
    check(statistics.median(p['qtime']) < 1000 and max(p['qdepth']) <= 2,
          'prio: probes do not queue (own delay median %.3f ms, own depth max %d)'
          % (statistics.median(p['qtime']) / 1e3, max(p['qdepth'])))
    check(p['last_data_qdepth'][-1] == 0, 'prio: last_data_qdepth returns to 0 when the queue empties')
    check(140e3 <= max(p['last_data_qtime']) <= 220e3,
          'prio: data delay up to %.1f ms (about 45/250 s = 180 ms)' % (max(p['last_data_qtime']) / 1e3))
    ratio = max(p['last_data_qtime']) / max(f['last_data_qtime'])
    check(2.4 <= ratio <= 3.6, 'same backlog, data delay %.2fx longer in prio (expected 3x)' % ratio)

    print('PASS' if check.ok else 'FAIL')
    sys.exit(0 if check.ok else 1)


if __name__ == '__main__':
    main()
