#!/usr/bin/env python3
# Paper, Phase 1 (paper/ANALYSIS_PLAN.md): what every analysis script shares.
# Seed sets, run loading through the existing code, provenance and output.
# Nothing here changes the existing analysis code; it is only imported.
# Run the scripts from the repository root.
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
for _p in ('analysis', 'analysis/ml', 'analysis/m4', 'analysis/m5'):
    sys.path.insert(0, os.path.join(ROOT, _p))
import cells as C  # noqa: E402
import crossval as CV  # noqa: E402
import evaluate_m4 as E  # noqa: E402
import explore_inhand as X  # noqa: E402
import freeze as F  # noqa: E402
import freeze_egress as FE  # noqa: E402
import score as S  # noqa: E402

RESULTS = os.path.join(ROOT, 'paper', 'results')
FIGS = os.path.join(ROOT, 'paper', 'figs')
M4_SPLIT = 'data/m4-split.json'
M5_RESULT = {'A': 'data/m5-result.json', 'B': 'data/m5b-result.json'}
PREFIXES = {'A': S.CAMPAIGNS['A']['prefixes'], 'B': S.CAMPAIGNS['B']['prefixes']}
HORIZONS = (10, 25)
PERIOD_MS = 2.0


def log(msg):
    print('[%s] %s' % (time.strftime('%H:%M:%S'), msg), file=sys.stderr, flush=True)


def git(*args):
    return subprocess.run(('git',) + args, capture_output=True, text=True, cwd=ROOT).stdout.strip()


def provenance(script, inputs):
    """What every output JSON carries: exploratory, no verdict changed, the
    script, the commit it ran at (and whether tracked files differed), inputs."""
    return {'exploratory': True, 'changes_registered_verdict': False, 'script': script,
            'commit': git('rev-parse', 'HEAD'), 'tracked_changes': bool(git('status', '--porcelain', '-uno')),
            'inputs': list(inputs), 'written': time.strftime('%Y-%m-%d %H:%M:%S')}


def load_json(path):
    with open(os.path.join(ROOT, path)) as f:
        return json.load(f)


def write_result(name, obj):
    os.makedirs(RESULTS, exist_ok=True)
    path = os.path.join(RESULTS, name + '.json')
    with open(path, 'w') as f:
        json.dump(obj, f, indent=1)
    log('wrote %s' % os.path.relpath(path, ROOT))
    return path


# ---- seed sets ---------------------------------------------------------------

def m4_split():
    return load_json(M4_SPLIT)


def m4_test():
    """(prefixes, seeds): Milestone 4's 10 test seeds."""
    sp = m4_split()
    return sp['prefixes'], sorted(int(s) for s in sp['test'])


def m4_train():
    sp = m4_split()
    return sp['prefixes'], sorted(int(s) for s in sp['train'])


def m4_all():
    """(prefixes, seeds): the 27 kept Milestone 4 seeds Milestone 5 froze on."""
    sp = m4_split()
    return sp['prefixes'], F.existing_seeds(sp)


def m5(campaign):
    """(prefixes, seeds): the kept seeds of a Milestone 5 campaign, as scored."""
    return PREFIXES[campaign], [int(s) for s in load_json(M5_RESULT[campaign])['kept']]


def prefix(prefixes, mode, seed):
    return '%s%03d' % (prefixes[mode], seed)


def load_runs(prefixes, seeds, mode, egress_from=None, rows=False):
    """cells.load_run for each seed of one transport; with rows=True also the
    s1 hop rows trimmed as cells.prepare trims them."""
    out = []
    for s in seeds:
        p = prefix(prefixes, mode, s)
        r = C.load_run(p, egress_from)
        if rows:
            out.append((r, S.trimmed(C.s1_rows(p + '.csv'), r['n'])))
        else:
            out.append(r)
    return out
