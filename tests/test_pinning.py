#!/usr/bin/env python3
# CPU pinning prefix for the BMv2 launch command (no root, no Mininet run).
#   ~/p4dev-python-venv/bin/python tests/test_pinning.py
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'utils'))
from p4runtime_switch import taskset_prefix  # noqa: E402

assert taskset_prefix(None) == '', taskset_prefix(None)
assert taskset_prefix('') == ''
assert taskset_prefix('2,3') == 'taskset -c 2,3 '
assert taskset_prefix('4-5') == 'taskset -c 4-5 '
assert taskset_prefix(3) == 'taskset -c 3 '      # bare int from JSON
# The prefix goes into a shell command string, so anything but a cpu list is refused.
for bad in ('2;rm -rf /', '2 3', 'a', '2,', '-1', '2,,3'):
    try:
        taskset_prefix(bad)
    except ValueError:
        continue
    raise AssertionError('accepted %r' % bad)
print('ok')
