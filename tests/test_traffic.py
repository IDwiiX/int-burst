#!/usr/bin/env python3
# Burst schedule, payload format and sink counting (no network).
#   .venv/bin/python tests/test_traffic.py
import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'traffic'))
from udp_burst import (make_schedule, n_packets, pack_payload, pct,  # noqa: E402
                       unpack_payload, HDR_LEN)
from udp_sink import RxStats  # noqa: E402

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
print('ok')
