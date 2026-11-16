#!/usr/bin/env python3
# scripts/gen_dataset.sh, which runs it skips as already recorded: only those
# whose .run record is complete. The function is taken out of the script and
# run on hand-made records; the testbed is not needed.
#   .venv/bin/python tests/test_gen_dataset_skip.py
import os
import re
import subprocess
import tempfile

REPO = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
src = open(os.path.join(REPO, 'scripts', 'gen_dataset.sh')).read()
fn = re.search(r'^run_complete\(\) \{\n.*?^\}\n', src, re.S | re.M).group(0)
# The loop skips on the record, not on the CSV being there.
assert 'if run_complete "$OUT/$name" && [ -z "${OVERWRITE:-}" ]; then' in src
assert '[ -e "$OUT/$name.csv" ] && [ -z "${OVERWRITE:-}" ]' not in src


def complete(base):
    return subprocess.run(['bash', '-c', fn + 'run_complete "$1"', 'x', base]).returncode == 0


def write(path, text=''):
    with open(path, 'w') as f:
        f.write(text)


with tempfile.TemporaryDirectory() as d:
    b = lambda name: os.path.join(d, name)
    # Finished runs, passed or failed: skipped.
    write(b('ok.csv'), 'x\n')
    write(b('ok.run'), 'run=ok\nseed=1\ncheck_csv=pass\n')
    write(b('bad.csv'), 'x\n')
    write(b('bad.run'), 'run=bad\nseed=2\nprobe_queue_drops_check=fail\ncheck_csv=fail\n')
    assert complete(b('ok')) and complete(b('bad'))
    # Interrupted: the collector wrote a CSV, the record was never written.
    write(b('cut.csv'), 'x\n')
    assert not complete(b('cut'))
    # Never started.
    assert not complete(b('none'))
    # Aborted on a mode mismatch: a .run without a recording.
    write(b('mm.run'), 'run=mm\nseed=3\ncheck_csv=fail\naborted=mode_mismatch\n')
    assert not complete(b('mm'))
    # A record cut while being written (no check_csv line yet).
    write(b('half.csv'), 'x\n')
    write(b('half.run'), 'run=half\nseed=4\nmode=fifo\n')
    assert not complete(b('half'))
print('ok')
