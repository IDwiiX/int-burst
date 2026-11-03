#!/usr/bin/env python3
# Train/test split by run, never by sample: every sample of a run lands on the
# same side, so a model never sees the test runs' bursts during training.
#   .venv/bin/python analysis/split.py 'data/ds*.csv' [--test-frac 0.3] [--seed 0] [--out data/split.json]
# Runs are the <prefix>.csv files given (globs are expanded). A run is used only
# if its <prefix>.run record (scripts/gen_dataset.sh) says check_csv=pass; the
# others are listed under "excluded" with the reason. analyze.py --split reads
# the output.
import argparse
import glob
import json
import os
import random
import sys

sys.path.insert(0, os.path.dirname(__file__))
from check_csv import read_kv  # noqa: E402


def split_runs(runs, test_frac=0.3, seed=0):
    """Shuffle sorted run ids with Random(seed); the first round(frac*n) are test.
    Keeps at least one run on each side once there are two runs."""
    runs = sorted(runs)
    n = len(runs)
    if n < 2:
        return runs, []
    n_test = min(n - 1, max(1, int(test_frac * n + 0.5)))
    order = runs[:]
    random.Random(seed).shuffle(order)
    return sorted(order[n_test:]), sorted(order[:n_test])


def eligible(prefix):
    if not os.path.exists(prefix + '.csv'):
        return False, 'no .csv'
    rec = read_kv(prefix + '.run')
    if rec is None:
        return False, 'no .run record'
    if rec.get('check_csv') != 'pass':
        return False, 'check_csv=%s' % rec.get('check_csv')
    return True, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('csv', nargs='+', help="run CSVs or globs, e.g. 'data/ds*.csv'")
    ap.add_argument('--test-frac', type=float, default=0.3)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--out', default='data/split.json')
    a = ap.parse_args()

    paths = sorted({p for pat in a.csv for p in (glob.glob(pat) or [pat])})
    prefixes = [os.path.splitext(p)[0] for p in paths if p.endswith('.csv')]
    ok, excluded = [], {}
    for p in prefixes:
        good, why = eligible(p)
        if good:
            ok.append(p)
        else:
            excluded[p] = why
    if len(ok) < 2:
        sys.exit('need at least 2 usable runs, have %d (excluded: %s)' % (len(ok), excluded))
    train, test = split_runs(ok, a.test_frac, a.seed)
    res = {'seed': a.seed, 'test_frac': a.test_frac, 'train': train, 'test': test,
           'excluded': excluded}
    with open(a.out, 'w') as f:
        json.dump(res, f, indent=2)
    print('%d runs: %d train, %d test, %d excluded' % (len(prefixes), len(train), len(test), len(excluded)))
    print('test: %s' % ' '.join(os.path.basename(p) for p in test))
    for p, why in excluded.items():
        print('excluded %s: %s' % (p, why))
    print('wrote %s' % a.out)


if __name__ == '__main__':
    main()
