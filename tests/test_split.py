#!/usr/bin/env python3
# Train/test split by run.
#   .venv/bin/python tests/test_split.py
import os
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'analysis'))
from split import eligible, split_runs  # noqa: E402

runs = ['data/ds%03d' % i for i in range(1, 21)]
train, test = split_runs(runs, test_frac=0.3, seed=0)
assert len(test) == 6 and len(train) == 14, (len(train), len(test))
assert not set(train) & set(test) and sorted(train + test) == runs     # disjoint, complete
assert split_runs(list(reversed(runs)), 0.3, 0) == (train, test)        # input order irrelevant
assert split_runs(runs, 0.3, 0) == (train, test)                        # deterministic
assert split_runs(runs, 0.3, 1)[1] != test                              # seed matters
assert train == sorted(train) and test == sorted(test)
# Always at least one run on each side once there are two runs.
assert split_runs(['a', 'b'], 0.01, 0)[1] != [] and split_runs(['a', 'b'], 0.99, 0)[0] != []
assert split_runs(['a'], 0.3, 0) == (['a'], [])
assert split_runs([], 0.3, 0) == ([], [])

# Eligibility comes from the run record gen_dataset.sh writes (<run>.run).
with tempfile.TemporaryDirectory() as d:
    ok, bad, norun, nocsv = (os.path.join(d, n) for n in ('ok', 'bad', 'norun', 'nocsv'))
    for p in (ok, bad, norun):
        open(p + '.csv', 'w').close()
    open(ok + '.run', 'w').write('seed=1\ncheck_csv=pass\n')
    open(bad + '.run', 'w').write('seed=2\ncheck_csv=fail\n')
    open(nocsv + '.run', 'w').write('seed=3\ncheck_csv=pass\n')
    assert eligible(ok) == (True, None)
    assert eligible(bad) == (False, 'check_csv=fail')
    assert eligible(norun) == (False, 'no .run record')
    assert eligible(nocsv) == (False, 'no .csv')
print('ok')
