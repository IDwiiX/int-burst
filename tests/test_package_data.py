#!/usr/bin/env python3
# scripts/package_data.sh on a small made-up data folder: what goes into the
# archive, the checksums, and that it refuses an incomplete set.
#   .venv/bin/python tests/test_package_data.py
import os
import subprocess
import tarfile
import tempfile

REPO = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
SCRIPT = os.path.join(REPO, 'scripts', 'package_data.sh')
RUNS = ('ds001', 'm4-fifo-101', 'm5-prio-201', 'm5b-fifo-231', 'm5b-cal2-fifo-200')


def run(d, runs):
    data, out = os.path.join(d, 'data'), os.path.join(d, 'out')
    os.makedirs(data)
    for r in runs:
        for ext in ('csv', 'run', 'sent', 'collector.log'):
            with open(os.path.join(data, r + '.' + ext), 'w') as f:
                f.write('%s %s\n' % (r, ext))
    for other in ('try001.csv', 'm4-report.json', 'm5-prereg.md', 'a.csv'):       # not recordings of the paper
        open(os.path.join(data, other), 'w').close()
    r = subprocess.run([SCRIPT], env=dict(os.environ, DATA=data, OUT=out, EXPECT='5'), capture_output=True, text=True)
    return r, out


with tempfile.TemporaryDirectory() as d:
    r, out = run(d, RUNS)
    assert r.returncode == 0, r.stderr
    tar = [f for f in os.listdir(out) if f.endswith('.tar.xz')]
    assert len(tar) == 1
    with tarfile.open(os.path.join(out, tar[0])) as t:
        t.extractall(d, filter='data')
        names = t.getnames()
    top = os.path.join(d, tar[0][:-len('.tar.xz')])
    files = sorted(os.listdir(os.path.join(top, 'data')))
    assert files == sorted('%s.%s' % (r, e) for r in RUNS for e in ('csv', 'run', 'sent', 'collector.log')), files
    assert os.path.exists(os.path.join(top, 'README.md')) and not any(n.startswith('/') or '..' in n for n in names)
    # The checksums inside cover every file and verify; the one outside is the archive's.
    assert len(open(os.path.join(top, 'SHA256SUMS')).read().splitlines()) == len(files) + 1      # + README.md
    assert subprocess.run(['sha256sum', '-c', '--quiet', 'SHA256SUMS'], cwd=top).returncode == 0
    assert subprocess.run(['sha256sum', '-c', '--quiet', tar[0] + '.sha256'], cwd=out).returncode == 0

# One recording missing: no archive.
with tempfile.TemporaryDirectory() as d:
    r, out = run(d, RUNS[:-1])
    assert r.returncode != 0 and '4 recordings' in r.stderr and not os.path.isdir(out)
print('ok')
