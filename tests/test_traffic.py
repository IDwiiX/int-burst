#!/usr/bin/env python3
# Burst schedule, payload format and sink counting (no network).
#   .venv/bin/python tests/test_traffic.py
import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'traffic'))
from udp_burst import (build_events, flow_schedule, make_schedule, n_packets,  # noqa: E402
                       pack_payload, pct, unpack_payload, HDR_LEN)
from udp_sink import RxStats  # noqa: E402
from send_probes import INT_VERSION, probe_payload  # noqa: E402

S = 1_000_000_000

# Fixed mode: ON first, then OFF, repeated. Times are integer ns from t0.
sch = make_schedule(random.Random(1), on=0.3, off=1.0, dist='fixed', min_s=0.05, duration=3.0)
assert sch == [(0, 3 * S // 10), (13 * S // 10, 16 * S // 10), (26 * S // 10, 29 * S // 10)], sch
# The last ON period is cut at the duration, never past it.
sch = make_schedule(random.Random(1), on=0.3, off=1.0, dist='fixed', min_s=0.05, duration=2.8)
assert sch[-1] == (26 * S // 10, 28 * S // 10), sch
# A duration that ends exactly at an ON start gives no zero-length burst.
sch = make_schedule(random.Random(1), on=0.3, off=1.0, dist='fixed', min_s=0.05, duration=2.6)
assert len(sch) == 2, sch
# --off 0: one ON period over the whole duration (benchmark mode).
assert make_schedule(random.Random(1), on=5, off=0, dist='fixed', min_s=0.05, duration=10) == [(0, 10 * S)]

# Exp mode: deterministic per seed, floored at min_s, means near the targets.
a = make_schedule(random.Random(7), on=0.3, off=1.0, dist='exp', min_s=0.05, duration=600)
b = make_schedule(random.Random(7), on=0.3, off=1.0, dist='exp', min_s=0.05, duration=600)
c = make_schedule(random.Random(8), on=0.3, off=1.0, dist='exp', min_s=0.05, duration=600)
assert a == b and a != c
ons = [(e - s) / S for s, e in a[:-1]]          # the last one may be truncated
offs = [(a[i + 1][0] - a[i][1]) / S for i in range(len(a) - 1)]
assert min(ons) >= 0.05 and min(offs) >= 0.05, (min(ons), min(offs))
assert 0.25 < sum(ons) / len(ons) < 0.4, sum(ons) / len(ons)
assert 0.85 < sum(offs) / len(offs) < 1.15, sum(offs) / len(offs)
assert all(s < e for s, e in a) and all(a[i][1] < a[i + 1][0] for i in range(len(a) - 1))
assert a[-1][1] <= 600 * S

# Packets at s + i/rate for every such time before e.
assert n_packets(0, S, 1500) == 1500
assert n_packets(0, S // 3, 1000) == 334        # t = 0, 1 ms, ..., 333 ms
assert n_packets(0, 0, 1000) == 0

# Payload: !IIQ (seq, burst_id, tx_ns), zero padded to the requested length.
p = pack_payload(70000, 12, 123456789012345, 1000)
assert len(p) == 1000 and HDR_LEN == 16
assert unpack_payload(p) == (70000, 12, 123456789012345)
assert p[HDR_LEN:] == bytes(1000 - HDR_LEN)
assert len(pack_payload(1, 2, 3, 4)) == HDR_LEN   # never shorter than the header

# Nearest-rank percentile.
xs = list(range(1, 101))
assert pct(xs, 50) == 50 and pct(xs, 99) == 99 and pct(xs, 100) == 100 and pct([5], 99) == 5
assert pct([], 50) is None

# Multi-flow schedule: [(start_s, end_s, rate, flow)]. Flow i draws from
# Random(seed * 1000 + i) only, so adding a flow does not change the others.
kw = dict(duration=62, on_med=0.1, on_sigma=1.0, on_min=0.01, on_max=2.0, off_mean=0.5,
          r_lo=90, r_hi=300)
f3 = flow_schedule(1, 3, **kw)
assert f3 == flow_schedule(1, 3, **kw) and f3 != flow_schedule(2, 3, **kw)
f2 = flow_schedule(1, 2, **kw)
assert [x for x in f3 if x[3] < 2] == f2
for fl in range(3):
    b = [x for x in f3 if x[3] == fl]
    assert all(b[i][1] < b[i + 1][0] for i in range(len(b) - 1))       # no overlap
    assert all(0.01 - 1e-12 <= e - s_ <= 2.0 + 1e-12 for s_, e, _, _ in b[:-1])
    assert b[-1][1] <= 62
assert all(90 <= r <= 300 for _, _, r, _ in f3)
ons = [e - s_ for s_, e, _, _ in f3]
assert 0.08 < sorted(ons)[len(ons) // 2] < 0.12, sorted(ons)[len(ons) // 2]   # median ~100 ms

# Events: ON edges, packets at s + i/rate, OFF edges, in time order (ON before a
# packet at the same instant). Burst ids follow start time across flows. The
# aggregate state is "any flow on" and bg_rate the sum of active rates.
ev = build_events([(0.0, 1.0, 100.0, 0), (0.5, 1.5, 200.0, 1)])
edges = [x for x in ev if x[1] != 'pkt']
assert [(x[0], x[1], x[2]) for x in edges] == [
    (0, 'on', 0), (500_000_000, 'on', 1), (1_000_000_000, 'off', 0), (1_500_000_000, 'off', 1)], edges
assert [x[3:] for x in edges] == [(0, 100.0, 1, 100.0), (1, 200.0, 2, 300.0),
                                  (0, 100.0, 1, 200.0), (1, 200.0, 0, 0.0)], edges
pk = [x for x in ev if x[1] == 'pkt']
assert sum(1 for x in pk if x[2] == 0) == 100 and sum(1 for x in pk if x[2] == 1) == 200
assert [x[0] for x in ev] == sorted(x[0] for x in ev)
assert ev[0][1] == 'on' and ev[1][1] == 'pkt' and ev[1][0] == 0
assert pk[1][0] == 10_000_000                     # flow 0 at 100 pps: every 10 ms

# Sink: seq 5 lost, 3 arrives late (one reorder), then a duplicate 3.
rx = RxStats()
for seq, bid, rxt in [(0, 0, 10), (1, 0, 20), (2, 0, 30), (4, 1, 40), (3, 0, 50), (3, 0, 60), (6, 1, 70)]:
    rx.add(seq, bid, tx_ns=rxt - 5, rx_ns=rxt)
s = rx.summary()
assert s['received'] == 7 and s['unique'] == 6 and s['duplicates'] == 1, s
assert s['reordered'] == 1 and s['max_seq'] == 6 and s['lost_inner'] == 1, s
rows = rx.burst_rows()
assert [r[:2] for r in rows] == [(0, 4), (1, 2)], rows      # unique packets per burst
assert rows[0][2:4] == (10, 50) and rows[1][2:4] == (40, 70), rows   # first/last rx
assert rows[0][4] == 5.0 / 1000 and rows[0][5] == 5 / 1000, rows    # delay mean/max in us
# Probe payload v2: shim {count = 0, version = 2}, seq, sender CLOCK_MONOTONIC
# in ns; 16 bytes, big-endian. The switches append 32-byte hop records.
assert INT_VERSION == 2
assert probe_payload(7, 0x0102030405060708) == bytes.fromhex('0000' '0002' '00000007' '0102030405060708')
assert len(probe_payload(2**32 - 1, 2**64 - 1)) == 16
print('ok')
