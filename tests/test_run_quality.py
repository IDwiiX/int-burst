#!/usr/bin/env python3
# Per-run quality table for the report.
#   .venv/bin/python tests/test_run_quality.py
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'analysis'))
from run_quality import is_late, side_summary, tex_rows  # noqa: E402

# Late = background edge-error p99 above 1 ms (step 2's acceptance limit).
assert is_late({'edge_err_us_p99': '1000.01'}) and not is_late({'edge_err_us_p99': '1000'})
assert is_late({'edge_err_us_p99': '600'}, limit_ms=0.5)

rows = [
    dict(run='ds001', side='test', stall_lo=0.001, stall=0.002, edge_p99_ms=0.30, late_max_ms=18.6, probe_late=76,
         bursts=37, predicted=33, late=False),
    dict(run='ds002', side='train', stall_lo=0.018, stall=0.020, edge_p99_ms=1.01, late_max_ms=16.1, probe_late=33,
         bursts=32, predicted=29, late=True),
    dict(run='ds003', side='train', stall_lo=0.001, stall=0.001, edge_p99_ms=0.89, late_max_ms=19.6, probe_late=22,
         bursts=29, predicted=26, late=False),
    dict(run='ds035', side='excluded', stall_lo=0.040, stall=0.050, edge_p99_ms=8.51, late_max_ms=40.3,
         probe_late=2105, bursts=40, predicted=30, late=True),
]
s = side_summary(rows)
# Stall share by the first rule (lower estimate) and by the corrected one (upper).
assert s['train'] == dict(runs=2, late=1, bursts=61, predicted=55, stall_lo=(0.018 + 0.001) / 2,
                       stall=(0.020 + 0.001) / 2), s['train']
assert s['test'] == dict(runs=1, late=0, bursts=37, predicted=33, stall_lo=0.001, stall=0.002), s['test']
assert 'excluded' not in s                       # summaries cover usable runs only

t = tex_rows(rows)
assert len(t) == 4
assert t[0] == r'ds001 & te & 0.10 & 0.20 & 0.30 & 18.6 & 76 & 37 & 33', t[0]
assert t[1].startswith(r'ds002$^\dagger$ & tr & 1.80 & 2.00 & 1.01'), t[1]
assert t[3].startswith(r'ds035$^\dagger$ & ex &'), t[3]
print('ok')
