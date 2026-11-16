#!/usr/bin/env python3
# XDP sink + collector CSV writer on crafted v1 and v2 probes, with no root and
# no kernel: build/parse_harness compiles xdp/int_sink.bpf.c and
# collector/csv_row.h as an ordinary program (tests/parse_harness.c). The
# verifier is not exercised here; it runs when the collector loads the program.
#   .venv/bin/python tests/test_parser.py
import io
import os
import struct
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.join(HERE, '..')
sys.path.insert(0, os.path.join(REPO, 'analysis', 'm4'))
from hops import read_hops  # noqa: E402

XDP_DROP, XDP_PASS = 1, 2
HOP_V2 = struct.Struct('!BBHIIIIHHII')
SEND_NS = 2**53 + 1                 # not representable as a float64


def udp_frame(payload, dport=5000):
    eth = bytes.fromhex('080000000202' '080000000200' '0800')
    ip = struct.pack('!BBHHHBBHII', 0x45, 0, 28 + len(payload), 0, 0, 62, 17, 0,
                     0x0a000101, 0x0a000202)
    return eth + ip + struct.pack('!HHHH', 40000, dport, 8 + len(payload), 0) + payload


def v2(seq, hops, count=None):
    """hops newest first, as on the wire."""
    body = struct.pack('!HHIQ', len(hops) if count is None else count, 2, seq, SEND_NS)
    return udp_frame(body + b''.join(HOP_V2.pack(*h) for h in hops))


def v1(seq, hops):
    return udp_frame(struct.pack('!HHI', len(hops), 0, seq) + b''.join(struct.pack('!IIII', *h) for h in hops))


# swid, flags, qdepth, qtime, egress_ts, ingress_ts, arr_cnt, ld_qdepth, arr_since (the spare
# field of the Milestone 4 program, which writes 0), ld_qtime, ld_ts
S1 = (1, 1, 65535, 115, 4000000001, 4000000000, 0xFFFFFFFE, 44, 37, 177500, 3999999000)
S2 = (2, 0, 3, 50, 5000000, 4999000, 12, 0, 0, 0, 0)
FRAMES = [
    v2(7, [S2, S1]),                                        # 0: two v2 hops
    v1(8, [(2, 0, 651, 347841705), (1, 20, 26700, 348357759)]),   # 1: two v1 hops
    v2(9, [S2, S1])[:-32],                                  # 2: count 2, second hop cut off
    v2(10, [S2, S2, S2, S1], count=6),                      # 3: count above MAX_HOPS
    udp_frame(b'x' * 40, dport=9000),                       # 4: other UDP
    udp_frame(struct.pack('!HHI', 0, 7, 1) + b'\0' * 40),   # 5: unknown probe version
    udp_frame(struct.pack('!HH', 1, 2) + b'\0' * 8),        # 6: v2 shim, probe header cut short
    bytes.fromhex('ffffffffffff' '080000000101' '0806') + b'\0' * 28,   # 7: ARP
    v2(11, []),                                             # 8: v2 probe that crossed no switch
]


def run(frames, env=None):
    subprocess.run(['make', '-s', 'build/parse_harness'], cwd=REPO, check=True)
    inp = b''.join(struct.pack('=I', len(f)) + f for f in frames)
    p = subprocess.run([os.path.join(REPO, 'build', 'parse_harness')], input=inp, check=True,
                       stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                       env=dict(os.environ, **(env or {})))
    err = p.stderr.decode().split('\n')
    verdicts = [int(x.split('=')[1]) for x in err if x.startswith('verdict=')]
    counters = {k: int(v) for k, v in (x.split('=') for x in err[len(verdicts)].split())}
    return p.stdout.decode(), verdicts, counters


csv, verdicts, cnt = run(FRAMES)
# INT probes of a known format are consumed, everything else goes up the stack.
assert verdicts == [XDP_DROP, XDP_DROP, XDP_DROP, XDP_DROP, XDP_PASS, XDP_PASS, XDP_PASS,
                    XDP_PASS, XDP_DROP], verdicts
assert cnt == {'pkts': 9, 'int_pkts': 5, 'records': 9, 'rb_fail': 0}, cnt
lines = csv.strip().split('\n')
assert lines[0] == ('ktime_ns,probe_seq,hop_index,swid,qdepth,qtime_us,egress_ts_us,version,flags,'
                    'send_ns,ingress_ts_us,arr_cnt,last_data_qdepth,last_data_qtime_us,'
                    'last_data_ts_us,arr_since'), lines[0]
# Frame 0: the wire order is newest first; hop_index is path order (s1 = 0).
assert lines[1] == '1000,7,1,2,3,50,5000000,2,0,%d,4999000,12,0,0,0,0' % SEND_NS, lines[1]
assert lines[2] == ('1000,7,0,1,65535,115,4000000001,2,1,%d,4000000000,4294967294,44,177500,'
                    '3999999000,37' % SEND_NS), lines[2]
# Frame 1: a v1 hop keeps its seven columns; the v2 columns stay empty.
assert lines[3] == '2000,8,1,2,0,651,347841705,0,,,,,,,,', lines[3]
assert lines[4] == '2000,8,0,1,20,26700,348357759,0,,,,,,,,', lines[4]
# Frame 2: only the hop that is fully there; frame 3: MAX_HOPS = 4 records.
assert lines[5].startswith('3000,9,1,2,') and lines[6].startswith('4000,10,5,2,'), lines[5:7]
assert [x.split(',')[2] for x in lines[6:10]] == ['5', '4', '3', '2'], lines[6:10]
assert len(lines) == 10

# The analysis reader takes the mixed file as written.
d = read_hops(io.StringIO(csv))
assert list(d['version']) == [2, 2, 0, 0, 2, 2, 2, 2, 2]
a = d.iloc[1]
assert (a['swid'], a['flags'], a['qdepth'], a['arr_cnt'], a['last_data_qdepth'],
        a['last_data_qtime_us'], a['last_data_ts_us'], a['ingress_ts_us'], a['send_ns']) == (
        1, 1, 65535, 0xFFFFFFFE, 44, 177500, 3999999000, 4000000000, SEND_NS), a
assert d.iloc[2:4][['flags', 'send_ns', 'arr_cnt', 'last_data_ts_us', 'arr_since']].isna().all().all()
assert list(d['arr_since'].iloc[:2]) == [0, 37]              # the last column, kept by the reader

# A full ring buffer loses that record only, and is counted.
csv2, verdicts2, cnt2 = run(FRAMES, {'RB_FAIL_AT': '2'})
assert cnt2 == {'pkts': 9, 'int_pkts': 5, 'records': 8, 'rb_fail': 1}, cnt2
assert verdicts2 == verdicts and csv2.strip().split('\n') == lines[:2] + lines[3:]
print('ok')
