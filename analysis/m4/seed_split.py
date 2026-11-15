#!/usr/bin/env python3
# Milestone 4 train/test split by seed (SPEC.md, "Data"): a seed is in train in
# both transports or in test in both.
#   .venv/bin/python analysis/m4/seed_split.py [--fifo data/m4-fifo-] [--prio data/m4-prio-]
#       [--out data/m4-split.json]
# The assignment is a shuffle of seeds 101-130 with Random(0), the first 10
# being test (the Milestone 2 rule). It depends on nothing but the seed list
# and was written into SPEC.md before the campaign. A seed is used only if both
# of its runs were recorded in the right mode and passed check_csv (the .run
# record of scripts/gen_dataset.sh); otherwise both runs are excluded, with the
# reason, and no other seed changes side.
import argparse
import json
import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from check_csv import read_kv  # noqa: E402
from split import eligible  # noqa: E402  (analysis/split.py, Milestone 2)

SEEDS = range(101, 131)
N_TEST = 10
SHUFFLE_SEED = 0
MODES = ('fifo', 'prio')


def assign(seeds=SEEDS, n_test=N_TEST, seed=SHUFFLE_SEED):
    """(train, test), each ascending."""
    order = sorted(seeds)
    random.Random(seed).shuffle(order)
    return sorted(order[n_test:]), sorted(order[:n_test])


def seed_status(seed, prefixes):
    """None if both runs of the seed can be used, else the reason."""
    why = []
    for mode in MODES:
        p = '%s%03d' % (prefixes[mode], seed)
        ok, reason = eligible(p)
        if ok and read_kv(p + '.run').get('mode') != mode:
            reason = 'recorded as mode=%s' % read_kv(p + '.run').get('mode')
        if reason:
            why.append('%s: %s' % (mode, reason))
    return '; '.join(why) or None


def split_seeds(status):
    """status: {seed: None or reason} -> train, test (seeds), excluded {seed: reason}."""
    train, test = assign()
    return {'train': [s for s in train if status[s] is None],
            'test': [s for s in test if status[s] is None],
            'excluded': {s: status[s] for s in sorted(status) if status[s] is not None}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--fifo', default='data/m4-fifo-', help='run prefix before the 3-digit seed')
    ap.add_argument('--prio', default='data/m4-prio-')
    ap.add_argument('--out', default='data/m4-split.json')
    a = ap.parse_args()

    prefixes = {'fifo': a.fifo, 'prio': a.prio}
    out = split_seeds({s: seed_status(s, prefixes) for s in SEEDS})
    out.update(seeds=[SEEDS[0], SEEDS[-1]], shuffle_seed=SHUFFLE_SEED, prefixes=prefixes)
    with open(a.out, 'w') as f:
        json.dump(out, f, indent=1)
    print('train: %d seeds  %s' % (len(out['train']), ' '.join(map(str, out['train']))))
    print('test:  %d seeds  %s' % (len(out['test']), ' '.join(map(str, out['test']))))
    for s, why in out['excluded'].items():
        print('excluded: seed %d (both runs): %s' % (s, why))
    print('wrote %s' % a.out)


if __name__ == '__main__':
    main()
