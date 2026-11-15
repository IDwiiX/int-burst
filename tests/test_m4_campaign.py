#!/usr/bin/env python3
# scripts/m4_campaign.sh with a stand-in for gen_dataset.sh: which runs it asks
# for, in which order, and that it stops when gen_dataset.sh reports an error.
#   .venv/bin/python tests/test_m4_campaign.py
import os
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

    def campaign(*args, **env):
        if os.path.exists(log):
            os.remove(log)
        r = subprocess.run([os.path.join(REPO, 'scripts', 'm4_campaign.sh')] + list(args),
                           env=dict(os.environ, GEN=gen, **env), stdout=subprocess.DEVNULL,
                           stderr=subprocess.DEVNULL)
        return r.returncode, open(log).read().split('\n')[:-1]

    rc, calls = campaign()
    assert rc == 0 and len(calls) == 60, (rc, len(calls))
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
print('ok')
