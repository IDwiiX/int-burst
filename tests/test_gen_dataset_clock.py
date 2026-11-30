#!/usr/bin/env python3
# scripts/gen_dataset.sh, Milestone 5 additions (data/m5-prereg.md, Amendment 2
# section 5 and Amendment 3): the tool versions in every .run record and the
# per-run log of CLOCK_REALTIME - CLOCK_MONOTONIC. The version function is
# taken out of the script and run; the rest is checked in the script's text
# (the testbed is not needed).
#   .venv/bin/python tests/test_gen_dataset_clock.py
import glob
import os
import re
import shutil
import subprocess

REPO = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
path = os.path.join(REPO, 'scripts', 'gen_dataset.sh')
src = open(path).read()
assert subprocess.run(['bash', '-n', path]).returncode == 0

# ---- versions ------------------------------------------------------------------
fn = re.search(r'^tool_versions\(\) \{\n.*?^\}\n', src, re.S | re.M).group(0)


def versions(env=None):
    r = subprocess.run(['bash', '-c', 'set -Eeuo pipefail\n' + fn + 'tool_versions'], capture_output=True,
                       text=True, env=env)
    assert r.returncode == 0, r.stderr
    return [tuple(line.split('=', 1)) for line in r.stdout.splitlines()]


v = versions()
assert [k for k, _ in v] == ['kernel', 'bmv2', 'p4c', 'bpftool'], v
v = dict(v)
assert v['kernel'] == os.uname().release and all(v.values()), v
# A tool that is installed must give its version, not "unknown".
for key, tool in (('bmv2', 'simple_switch_grpc'), ('p4c', 'p4c-bm2-ss')):
    if shutil.which(tool):
        assert v[key] != 'unknown', (key, v)
if glob.glob('/usr/lib/linux-tools/*/bpftool'):
    assert v['bpftool'] != 'unknown', v
# Without the tools on the PATH (and no bpftool where the Makefile looks), each
# is "unknown" and the run is still recorded.
v = dict(versions(dict(os.environ, PATH='/usr/bin:/bin', BPFTOOL_GLOB='/nonexistent/*/bpftool')))
assert v['bmv2'] == 'unknown' and v['p4c'] == 'unknown' and v['bpftool'] == 'unknown', v
assert v['kernel'] == os.uname().release
# Computed once, before the runs, and written into every record.
assert re.search(r'^versions=\$\(tool_versions\)$', src, re.M)

# ---- the clock log ---------------------------------------------------------------
run_one = re.search(r'^run_one\(\) \{\n.*?^\}\n', src, re.S | re.M).group(0)
assert re.search(r'rm -f "\$base"\.\{[^}]*\bclock\b[^}]*\}', run_one), 'an old .clock is removed first'
start = run_one.index('"$CLOCK" log "$base.clock" &')
assert start < run_one.index('build/collector'), 'the log starts before the collector'
assert re.search(r'kpid=\$!\n', run_one) and 'PIDS=("$kpid" "$cpid" "$spid")' in run_one
stop = run_one.index('kill -TERM "$kpid"')
assert stop > run_one.index('kill -TERM "$cpid" "$spid"'), 'and stops after it'
assert run_one.index('"$CLOCK" summary "$base.clock"') > stop
# The record: versions and clock fields, check_csv still last.
rec = re.search(r'cat >"\$base\.run" <<EOF\n(.*?)^EOF\n', run_one, re.S | re.M).group(1).splitlines()
assert rec[-1] == 'check_csv=$check' and '$versions' in rec and '$clock_fields' in rec, rec
assert rec.index('$versions') < rec.index('$clock_fields') < len(rec) - 1
assert re.search(r'^CLOCK=\$\{CLOCK:-scripts/clock_gate\.py\}', src, re.M)
print('ok')
