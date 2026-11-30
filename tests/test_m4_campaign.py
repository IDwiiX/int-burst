#!/usr/bin/env python3
# scripts/m4_campaign.sh with stand-ins for gen_dataset.sh and the clock gate:
# which runs it asks for, in which order, that it stops when gen_dataset.sh
# reports an error, and that nothing is recorded unless the gate passes.
#   .venv/bin/python tests/test_m4_campaign.py
import os
import re
import stat
import subprocess
import tempfile

REPO = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')

with tempfile.TemporaryDirectory() as d:
    log, gen = os.path.join(d, 'calls'), os.path.join(d, 'gen.sh')
    with open(gen, 'w') as f:
        f.write('#!/bin/bash\necho "$MODE $DUR $PREFIX $*" >> %s\n'
                '[ "$MODE $2" = "${FAIL_AT:-}" ] && exit 3\nexit 0\n' % log)
    os.chmod(gen, os.stat(gen).st_mode | stat.S_IXUSR)
    gates, gate = os.path.join(d, 'gates'), os.path.join(d, 'gate.sh')
    with open(gate, 'w') as f:
        f.write('#!/bin/bash\necho "$*" >> %s\nexit ${GATE_RC:-0}\n' % gates)
    os.chmod(gate, os.stat(gate).st_mode | stat.S_IXUSR)

    def campaign(*args, **env):
        for f in (log, gates):
            open(f, 'w').close()
        r = subprocess.run([os.path.join(REPO, 'scripts', 'm4_campaign.sh')] + list(args),
                           env=dict(os.environ, GEN=gen, GATE=gate, **env), stdout=subprocess.DEVNULL,
                           stderr=subprocess.DEVNULL)
        return r.returncode, open(log).read().split('\n')[:-1]

    def gate_calls():
        return open(gates).read().split('\n')[:-1]

    rc, calls = campaign()
    assert rc == 0 and len(calls) == 60, (rc, len(calls))
    # Amendment 3 of data/m5-prereg.md: the clock gate once, before the first run.
    g = gate_calls()
    assert len(g) == 1 and re.fullmatch(r'gate --out data/m4-clockgate-\d{8}T\d{6}', g[0]), g
    # One run per call, 90 s, the mode in the prefix; every seed in both modes.
    want = {'%s 90 m4-%s- 1 %d' % (m, m, s) for s in range(101, 131) for m in ('fifo', 'prio')}
    assert set(calls) == want and len(set(calls)) == 60
    # The two runs of a seed are neighbours; odd seeds fifo first, even seeds prio first.
    assert calls[:4] == ['fifo 90 m4-fifo- 1 101', 'prio 90 m4-prio- 1 101',
                         'prio 90 m4-prio- 1 102', 'fifo 90 m4-fifo- 1 102']
    first = [c.split()[0] for c in calls[::2]]
    assert first.count('fifo') == 15 and first.count('prio') == 15

    rc, calls = campaign('105', '106')
    assert rc == 0 and [c.split()[0] + c.split()[-1] for c in calls] == [
        'fifo105', 'prio105', 'prio106', 'fifo106']

    # gen_dataset.sh exits 3 when the mode read back is not the one asked for.
    rc, calls = campaign('101', '103', FAIL_AT='prio 102')
    assert rc == 3 and calls[-1] == 'prio 90 m4-prio- 1 102' and len(calls) == 3, (rc, calls)
    # Milestone 5 records with the same procedure under another prefix
    # (CAMPAIGN=m5: campaign A; CAMPAIGN=m5b: seed 200 and campaign B), and
    # then the seeds must be named.
    rc, calls = campaign('201', '202', CAMPAIGN='m5')
    assert rc == 0 and calls == ['fifo 90 m5-fifo- 1 201', 'prio 90 m5-prio- 1 201',
                                 'prio 90 m5-prio- 1 202', 'fifo 90 m5-fifo- 1 202'], calls
    rc, calls = campaign('200', '200', CAMPAIGN='m5b')
    assert rc == 0 and calls == ['prio 90 m5b-prio- 1 200', 'fifo 90 m5b-fifo- 1 200'], calls
    # Seed 200 again (Amendment 3), under its own prefix, after its own gate.
    rc, calls = campaign('200', '200', CAMPAIGN='m5b-cal2')
    assert rc == 0 and calls == ['prio 90 m5b-cal2-prio- 1 200', 'fifo 90 m5b-cal2-fifo- 1 200'], calls
    assert re.fullmatch(r'gate --out data/m5b-cal2-clockgate-\d{8}T\d{6}', gate_calls()[0])
    # A failed gate: exit 4, no run asked for.
    rc, calls = campaign('231', '250', CAMPAIGN='m5b', GATE_RC='1')
    assert rc == 4 and calls == [] and len(gate_calls()) == 1, (rc, calls)
    open(log, 'w').close()
    open(gates, 'w').close()
    r = subprocess.run([os.path.join(REPO, 'scripts', 'm4_campaign.sh')],
                       env=dict(os.environ, GEN=gen, GATE=gate, CAMPAIGN='m5'),
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    assert r.returncode == 2 and open(log).read() == '' and gate_calls() == []
print('ok')
