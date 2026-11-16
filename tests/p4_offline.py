#!/usr/bin/env python3
# Offline check of p4/int_burst.p4 with no root and no Mininet: BMv2's
# --use-files mode reads <iface>_in.pcap and writes <iface>_out.pcap.
# Packets go through "s1" (in p2, out p3) and then "s2" (in p3, out p2), and
# the v2 hop records are decoded and checked field by field, in both modes:
#   fifo  probe_prio = 0: probes share queue 0 with the data
#   prio  probe_prio = 1: probes take queue 1 and pass the slow data queue
# pcap mode injects all packets at once, so this checks record contents, not
# queueing over time (tests/p4_timed.py does that).
# Run from the repo root:  ~/p4dev-python-venv/bin/python tests/p4_offline.py
# P4_PROGRAM=int_burst_egress runs the same checks on Milestone 5's variant
# (make p4-egress), whose spare field carries the non-probe arrivals between
# the probe's ingress and its egress.
import os
import re
import struct
import subprocess
import sys
import tempfile
import time

from scapy.all import ICMP, IP, UDP, Ether, Raw, conf, rdpcap, wrpcap

conf.verb = 0

PROGRAM = os.environ.get('P4_PROGRAM', 'int_burst')
EGRESS = PROGRAM == 'int_burst_egress'
JSON = os.path.abspath('build/%s.json' % PROGRAM)
THRIFT = 9190
HOP = struct.Struct('!BBHIIIIHHII')     # SPEC.md, "Wire format v2": 32 bytes
FIELDS = ('swid', 'flags', 'qdepth', 'qtime', 'egress_ts', 'ingress_ts', 'arr_cnt',
          'last_data_qdepth', 'spare', 'last_data_qtime', 'last_data_ts')
COUNTERS = ('MyIngress.arr_cnt', 'MyIngress.probe_in', 'MyEgress.data_out', 'MyEgress.probe_out')
SEND_NS = 0x0102030405060708
assert HOP.size == 32


def cli(cmds):
    return subprocess.run(['scripts/sswitch_cli.sh', '--thrift-port', str(THRIFT)], input=cmds,
                          text=True, check=True, stdout=subprocess.PIPE).stdout


def run_switch(workdir, swid, in_port, out_port, routes, pkts, setup='', wait=4):
    """Returns (packets out of out_port, {counter register: value at out_port})."""
    os.makedirs(workdir, exist_ok=True)
    wrpcap(os.path.join(workdir, 'p%d_in.pcap' % in_port), pkts)
    wrpcap(os.path.join(workdir, 'p%d_in.pcap' % out_port), [])
    sw = subprocess.Popen(
        ['simple_switch', '--use-files', '3', '--thrift-port', str(THRIFT),
         '-i', '%d@p%d' % (in_port, in_port), '-i', '%d@p%d' % (out_port, out_port), JSON,
         '--', '--priority-queues', '2'],
        cwd=workdir, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        time.sleep(1)
        cmds = 'table_set_default MyEgress.swid MyEgress.add_hop %d\n' % swid
        for prefix, mac, port in routes:
            cmds += 'table_add MyIngress.ipv4_lpm MyIngress.ipv4_forward %s => %s %d\n' % (prefix, mac, port)
        cli(cmds + setup)
        time.sleep(wait)
        out = cli(''.join('register_read %s %d\n' % (c, out_port) for c in COUNTERS))
        regs = dict(zip(COUNTERS, map(int, re.findall(r'\[%d\]= (\d+)' % out_port, out))))
    finally:
        sw.terminate()
        sw.wait()
    # BMv2 writes link type 0 here; the bytes are still Ethernet frames.
    return [Ether(bytes(p)) for p in rdpcap(os.path.join(workdir, 'p%d_out.pcap' % out_port))], regs


def eth_ip():
    return (Ether(src='08:00:00:00:01:01', dst='08:00:00:00:01:00') /
            IP(src='10.0.1.1', dst='10.0.2.2'))


def probe(seq, version=2):
    body = struct.pack('!HHIQ', 0, 2, seq, SEND_NS) if version == 2 else struct.pack('!HHI', 0, 0, seq)
    return eth_ip() / UDP(sport=40000, dport=5000) / Raw(body)


def data(n):
    return eth_ip() / UDP(sport=40000, dport=6000) / Raw(struct.pack('!I', n) + b'x' * 4)


def decode(p):
    """v2 probe -> (seq, send_ns, [hop dict, newest first]); anything else -> None."""
    if UDP not in p or p[UDP].dport != 5000:
        return None
    pl = bytes(p[UDP].payload)
    count, version = struct.unpack('!HH', pl[:4])
    if version != 2:
        return None
    seq, send_ns = struct.unpack('!IQ', pl[4:16])
    hops = [dict(zip(FIELDS, HOP.unpack(pl[16 + 32 * i:48 + 32 * i]))) for i in range(count)]
    return seq, send_ns, hops


def ip_ok(p, ttl):
    ip = p[IP]
    ref = IP(bytes(ip))
    del ref.chksum
    return ip.chksum == IP(bytes(ref)).chksum and ip.len == len(bytes(ip)) and ip.ttl == ttl


class Checks:
    def __init__(self):
        self.ok = True

    def __call__(self, cond, what):
        print('%s  %s' % ('ok  ' if cond else 'FAIL', what))
        self.ok = self.ok and bool(cond)


def main():
    check = Checks()
    tmp = tempfile.mkdtemp(prefix='p4off-')
    s1_routes = [('10.0.2.0/24', '08:00:00:00:02:00', 3)]
    s2_routes = [('10.0.2.2/32', '08:00:00:00:02:02', 2)]

    # ---- fifo: one queue, so the egress order is the ingress order ----------
    # data, data, probe 7, data, probe 8, ICMP (non-probe), old-format probe 9
    pkts = [data(0), data(1), probe(7), data(2), probe(8), eth_ip() / ICMP(), probe(9, version=0)]
    out1, reg1 = run_switch(os.path.join(tmp, 'fifo-s1'), 1, 2, 3, s1_routes, pkts)
    out2, reg2 = run_switch(os.path.join(tmp, 'fifo-s2'), 2, 3, 2, s2_routes, out1)
    print('fifo: %d packets out of s1, %d out of s2' % (len(out1), len(out2)))
    check(len(out1) == 7 and len(out2) == 7, 'all 7 packets cross both switches')
    check(all(ip_ok(p, 62) for p in out2), 'IPv4 checksum, length and ttl 62 on every packet')
    check(reg1 == {'MyIngress.arr_cnt': 4, 'MyIngress.probe_in': 3, 'MyEgress.data_out': 4,
                   'MyEgress.probe_out': 3}, 's1 counters at port 3: %s' % reg1)
    got = {d[0]: d for d in map(decode, out2) if d}
    check(sorted(got) == [7, 8], 'two v2 probes decoded: seq %s' % sorted(got))
    arr_s1 = {7: 2, 8: 3}                  # data packets ahead of each probe at s1
    for seq in sorted(got):
        _, send_ns, hops = got[seq]
        p = next(q for q in out2 if decode(q) and decode(q)[0] == seq)
        print('  probe %d hops (newest first): %s' % (seq, hops))
        check(send_ns == SEND_NS, 'probe %d: send_ns carried through unchanged' % seq)
        check(len(hops) == 2 and [h['swid'] for h in hops] == [2, 1],
              'probe %d: two hops, s2 then s1' % seq)
        check(p[UDP].len == 8 + 16 + 64 and p[UDP].chksum == 0,
              'probe %d: UDP length grew by 2 x 32, checksum 0' % seq)
        for h in hops:
            name = 's%d' % h['swid']
            if EGRESS:
                # 4 non-probe packets in all; whatever arrived during the probe's
                # stay is counted on top of what it saw at ingress.
                check(h['flags'] == 0 and h['arr_cnt'] + h['spare'] <= 4,
                      'probe %d %s: flags 0 (queue 0), arrivals during its stay %d, at most %d'
                      % (seq, name, h['spare'], 4 - h['arr_cnt']))
            else:
                check(h['flags'] == 0 and h['spare'] == 0, 'probe %d %s: flags 0 (queue 0), spare 0' % (seq, name))
            check(h['arr_cnt'] == arr_s1[seq], 'probe %d %s: arr_cnt %d = data packets ahead of it'
                  % (seq, name, h['arr_cnt']))
            check(0 < h['ingress_ts'] <= h['egress_ts'] and h['qtime'] <= h['egress_ts'] - h['ingress_ts'],
                  'probe %d %s: ingress_ts <= egress_ts, qtime within their difference' % (seq, name))
            # FIFO: the data packet ahead has already left and written the registers.
            check(0 < h['last_data_ts'] <= h['egress_ts'] and h['last_data_qdepth'] < 64
                  and h['last_data_qtime'] < 10**6,
                  'probe %d %s: last_data_* set by an earlier data packet' % (seq, name))
    old = [p for p in out2 if UDP in p and p[UDP].dport == 5000 and decode(p) is None]
    check(len(old) == 1 and bytes(old[0][UDP].payload) == struct.pack('!HHI', 0, 0, 9),
          'old-format probe forwarded with its payload untouched')

    # ---- prio: probes pass a data queue that drains at 20 pkt/s ------------
    pkts = [data(i) for i in range(6)] + [probe(7), probe(8)]
    setup = 'register_write MyIngress.probe_prio 0 1\nset_queue_rate 20 3 0\nset_queue_rate 0 3 1\n'
    out1, reg1 = run_switch(os.path.join(tmp, 'prio-s1'), 1, 2, 3, s1_routes, pkts, setup)
    print('prio: %d packets out of s1' % len(out1))
    check(len(out1) == 8, 'all 8 packets leave s1')
    check(reg1 == {'MyIngress.arr_cnt': 6, 'MyIngress.probe_in': 2, 'MyEgress.data_out': 6,
                   'MyEgress.probe_out': 2}, 's1 counters at port 3: %s' % reg1)
    where = [i for i, p in enumerate(out1) if decode(p)]
    check(len(where) == 2 and max(where) <= 2,
          'probes leave ahead of the queued data (positions %s of 8)' % where)
    for d in filter(None, map(decode, out1)):
        h = d[2][0]
        print('  probe %d hop: %s' % (d[0], h))
        check(h['flags'] == 1, 'probe %d: flags 1 (priority queue)' % d[0])
        check(h['arr_cnt'] == 6, 'probe %d: arr_cnt 6' % d[0])
        # All 6 data packets entered before the probes: nothing arrives during their stay.
        check(h['spare'] == 0, 'probe %d: spare / arrivals during its stay 0' % d[0])
        check(h['qdepth'] <= 1 and h['qtime'] < 50000,
              'probe %d: own queue nearly empty (depth %d, %d us)' % (d[0], h['qdepth'], h['qtime']))
        check(h['last_data_ts'] <= h['egress_ts'] and h['last_data_qdepth'] <= 5,
              'probe %d: last_data_* from the data queue (depth %d)' % (d[0], h['last_data_qdepth']))

    print('PASS' if check.ok else 'FAIL')
    sys.exit(0 if check.ok else 1)


if __name__ == '__main__':
    main()
