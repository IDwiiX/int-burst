#!/usr/bin/env python3
# Ceiling and operating-point rules of the forwarding benchmark.
#   .venv/bin/python tests/test_bench.py
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'analysis'))
from bench import ceiling, fine_rates, operating_point, parse_name, switch_loss  # noqa: E402

assert parse_name('s1s2-2500-3') == ('s1s2', 2500, 3)
assert parse_name('self-500-1') == ('self', 500, 1)

# Packets the sink socket dropped got through the switches; they are not switch loss.
assert switch_loss({'sent': '1000'}, {'unique': '950', 'sock_drops': '30'}) == 0.02
assert switch_loss({'sent': '1000'}, {'unique': '1000', 'sock_drops': 'None'}) == 0.0

# Ceiling: highest rate such that it and every lower rate have median loss < 1%.
# 2000 fails (median 3%), so the passing 2500 above it does not count.
losses = {500: [0, 0, 0], 1000: [0, 0.002, 0], 1500: [0.005, 0.02, 0.0],
          2000: [0.03, 0.05, 0.02], 2500: [0, 0, 0]}
assert ceiling(losses) == 1500
assert ceiling({500: [0.5]}) is None
assert ceiling({}) is None
assert ceiling({1000: [0], 500: [0]}) == 1000          # order of keys does not matter
# Fine pass: 100 pps steps strictly between the ceiling and the first failing rate.
assert fine_rates(losses) == [1600, 1700, 1800, 1900]
assert fine_rates({500: [0], 1000: [0]}) == []         # nothing failed yet

# Delay condition: a rate also fails if its median one-way delay exceeds 3x the
# median delay at the lowest rate (here 1100 us -> limit 3300 us, inclusive).
no_loss = {r: [0, 0, 0] for r in (500, 1000, 1500, 2000, 2500)}
delays = {500: [1000, 1100, 1200], 1000: [900] * 3, 1500: [3300] * 3,
          2000: [27000] * 3, 2500: [900] * 3}
assert ceiling(no_loss) == 2500                        # loss alone sees no knee
assert ceiling(no_loss, delays=delays) == 1500         # 2000 is saturated: 27 ms
assert fine_rates(no_loss, delays=delays) == [1600, 1700, 1800, 1900]
# Loss still applies with delays given; a rate without delay data is judged on loss.
assert ceiling(losses, delays={500: [1000]}) == 1500

# Operating point: probe + bg <= 0.7 C_s1, R <= 0.7 C_s2, probe < R < probe + bg,
# R = probe + bg/2 so the queue fills and drains at the same rate. Steps of 50 pps.
op = operating_point(3000, 3000, probe=1000)
assert (op['probe'], op['bg'], op['R']) == (1000, 1100, 1550), op
assert op['s1_load'] == 2100 and op['s2_load'] == 1550 and op['fill_pps'] == 550, op
op = operating_point(3000, 2000, probe=1000)             # R capped by s2: 0.7 * 2000
assert (op['bg'], op['R'], op['fill_pps'], op['drain_pps']) == (1100, 1400, 700, 400), op
assert operating_point(1600, 3000, probe=1000) is None   # only 100 pps left for bg
op = operating_point(1600, 3000, probe=500)
assert (op['bg'], op['R']) == (600, 800), op
assert operating_point(3000, 1400, probe=1000) is None   # R cap 980 <= probe
print('ok')
