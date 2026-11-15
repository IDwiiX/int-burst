#!/usr/bin/env python3
# Milestone 4 split by seed (analysis/m4/seed_split.py).
#   .venv/bin/python tests/test_m4_seed_split.py
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'analysis', 'm4'))
from seed_split import SEEDS, assign, seed_status, split_seeds  # noqa: E402

# The assignment written into SPEC.md before the campaign: it depends on
# nothing but the seed list, so no recording can move a seed across.
TEST = [101, 104, 106, 108, 111, 115, 118, 119, 127, 130]
train, test = assign()
assert list(SEEDS) == list(range(101, 131))
assert test == TEST and len(train) == 20 and sorted(train + test) == list(SEEDS)
assert assign(reversed(list(SEEDS))) == (train, test)

# A seed is used only if both of its runs pass; otherwise both go, and the
# other seeds stay where they were.
status = {s: None for s in SEEDS}
status[104] = 'fifo: check_csv=fail'
status[120] = 'prio: no .csv'
out = split_seeds(status)
assert out['test'] == [s for s in TEST if s != 104]
assert out['train'] == [s for s in train if s != 120]
assert out['excluded'] == {104: 'fifo: check_csv=fail', 120: 'prio: no .csv'}
assert split_seeds({s: None for s in SEEDS}) == {'train': train, 'test': test, 'excluded': {}}

# Status from the run records gen_dataset.sh writes, one per mode.
with tempfile.TemporaryDirectory() as d:
    def rec(mode, seed, check, csv=True):
        p = os.path.join(d, 'm4-%s-%03d' % (mode, seed))
        if csv:
            open(p + '.csv', 'w').close()
        open(p + '.run', 'w').write('seed=%d\nmode=%s\ncheck_csv=%s\n' % (seed, mode, check))

    for mode in ('fifo', 'prio'):
        rec(mode, 101, 'pass')
    rec('fifo', 102, 'pass'), rec('prio', 102, 'fail')
    rec('fifo', 103, 'fail'), rec('prio', 103, 'fail')
    rec('fifo', 104, 'pass'), rec('prio', 104, 'pass', csv=False)
    rec('fifo', 105, 'pass'), rec('fifo', 105, 'pass')
    open(os.path.join(d, 'm4-prio-105.csv'), 'w').close()
    open(os.path.join(d, 'm4-prio-105.run'), 'w').write('seed=105\nmode=fifo\ncheck_csv=pass\n')
    pre = {m: os.path.join(d, 'm4-%s-' % m) for m in ('fifo', 'prio')}
    assert seed_status(101, pre) is None
    assert seed_status(102, pre) == 'prio: check_csv=fail'
    assert seed_status(103, pre) == 'fifo: check_csv=fail; prio: check_csv=fail'
    assert seed_status(104, pre) == 'prio: no .csv'
    assert seed_status(105, pre) == 'prio: recorded as mode=fifo'      # the wrong transport
    assert seed_status(106, pre) == 'fifo: no .csv; prio: no .csv'
print('ok')
