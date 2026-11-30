#!/usr/bin/env python3
# scripts/clock_gate.py (Milestone 5, Amendment 3): the gate before a campaign
# and the per-run log of CLOCK_REALTIME - CLOCK_MONOTONIC. The waiting loop
# runs on made-up samples; the command line runs with a stand-in systemctl and
# hv_utils parameter, so the result does not depend on this machine's state.
#   .venv/bin/python tests/test_clock_gate.py
import os
import signal
import stat
import subprocess
import sys
import tempfile
import time

REPO = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
sys.path.insert(0, os.path.join(REPO, 'scripts'))
import clock_gate as G  # noqa: E402

GATE = os.path.join(REPO, 'scripts', 'clock_gate.py')
MS = 1_000_000

# ---- changes between consecutive samples ------------------------------------
off = [5 * MS, 5 * MS + 20_000, 5 * MS - 10_000, 1205 * MS, 1205 * MS]
assert G.changes(off, MS) == [(3, 1200 * MS + 10_000)]                 # index of the later sample, size
assert G.changes(off[:3], MS) == [] and G.changes([], MS) == [] and G.changes([7], MS) == []
assert G.changes([0, -2 * MS], MS) == [(1, -2 * MS)]                   # backward counts too
assert G.changes([0, MS], MS) == []                                     # the limit itself passes
rows = [('t%d' % i, float(i), o, 100) for i, o in enumerate(off)]
s = G.summary(rows, MS)
assert s == {'clock_samples': 5, 'clock_changes': 1, 'clock_max_change_ms': 1200.01}, s
assert G.summary([], MS) == {'clock_samples': 0, 'clock_changes': 0, 'clock_max_change_ms': 0.0}

# ---- both time syncs must be paused -------------------------------------------
assert G.paused({'systemd-timesyncd': 'inactive', 'hv_utils.timesync_implicit': 'N'})
assert G.paused({'systemd-timesyncd': 'inactive', 'hv_utils.timesync_implicit': 'absent'})
assert not G.paused({'systemd-timesyncd': 'active', 'hv_utils.timesync_implicit': 'N'})
assert not G.paused({'systemd-timesyncd': 'activating', 'hv_utils.timesync_implicit': 'N'})
assert not G.paused({'systemd-timesyncd': 'inactive', 'hv_utils.timesync_implicit': 'Y'})

# ---- the waiting loop: stops at the first change over the limit ---------------
def feed(offsets):
    it = iter(offsets)
    return lambda: ('w', 0.0, next(it), 50)


rows, bad = G.watch(feed([0, 10, 20, 30]), 4, MS, sleep=lambda: None)
assert len(rows) == 4 and bad is None
rows, bad = G.watch(feed([0, 10, 2 * MS, 2 * MS, 2 * MS]), 5, MS, sleep=lambda: None)
assert len(rows) == 3 and bad == (2, 2 * MS - 10)


# ---- the command line --------------------------------------------------------
def fake_env(d, timesyncd, implicit):
    sc = os.path.join(d, 'systemctl')
    with open(sc, 'w') as f:
        f.write('#!/bin/bash\necho %s\n' % timesyncd)
    os.chmod(sc, os.stat(sc).st_mode | stat.S_IXUSR)
    p = os.path.join(d, 'timesync_implicit')
    with open(p, 'w') as f:
        f.write(implicit + '\n')
    return dict(os.environ, CLOCK_GATE_SYSTEMCTL=sc, CLOCK_GATE_IMPLICIT=p)


with tempfile.TemporaryDirectory() as d:
    out = os.path.join(d, 'gate')
    # Time sync on: refused at once, before any waiting, and the reason written down.
    for ts, hv in (('active', 'N'), ('inactive', 'Y')):
        t0 = time.monotonic()
        r = subprocess.run([sys.executable, GATE, 'gate', '--out', out, '--seconds', '600'],
                           env=fake_env(d, ts, hv), capture_output=True, text=True)
        assert r.returncode == 1 and time.monotonic() - t0 < 10, (r.returncode, r.stderr)
        txt = open(out + '.txt').read()
        assert txt.startswith('clock gate: FAIL\n') and 'time sync is not paused' in txt, txt
        assert 'systemd-timesyncd=%s' % ts in txt and 'hv_utils.timesync_implicit=%s' % hv in txt
    # Paused: samples for the time asked and writes both files.
    r = subprocess.run([sys.executable, GATE, 'gate', '--out', out, '--seconds', '2', '--interval', '0.5'],
                       env=fake_env(d, 'inactive', 'N'), capture_output=True, text=True)
    txt = open(out + '.txt').read()
    tsv = open(out + '.tsv').read().splitlines()
    assert tsv[0] == 'wall\tmono_s\toffset_ns\twidth_ns' and len(tsv) - 1 >= 4, tsv
    # A real step of this machine's clock can fall into these 2 s: then FAIL, which is right.
    assert r.returncode in (0, 1) and txt.startswith('clock gate: %s\n' % ('PASS' if r.returncode == 0 else 'FAIL'))
    assert 'limit 1.000 ms' in txt and 'samples: %d' % (len(tsv) - 1) in txt, txt

    # The per-run log: one sample per interval until stopped, then the .run fields.
    log = os.path.join(d, 'run.clock')
    p = subprocess.Popen([sys.executable, GATE, 'log', log, '--interval', '0.25'])
    time.sleep(1.6)
    p.send_signal(signal.SIGTERM)
    assert p.wait(timeout=10) == 0
    n = len(open(log).read().splitlines()) - 1
    assert n >= 4, n
    r = subprocess.run([sys.executable, GATE, 'summary', log], capture_output=True, text=True, check=True)
    kv = dict(line.split('=', 1) for line in r.stdout.splitlines())
    assert list(kv) == ['clock_samples', 'clock_changes', 'clock_max_change_ms'] and kv['clock_samples'] == str(n), kv
    # A missing trace gives unknown fields, not an error, so the run is still recorded.
    r = subprocess.run([sys.executable, GATE, 'summary', os.path.join(d, 'none.clock')],
                       capture_output=True, text=True, check=True)
    assert r.stdout == 'clock_samples=unknown\nclock_changes=unknown\nclock_max_change_ms=unknown\n', r.stdout
print('ok')
