#!/usr/bin/env python3
# Paper, Phase 1, item 3 (paper/ANALYSIS_PLAN.md): margin sensitivity of P1 and
# P5 on Milestone 5. Exploratory; changes no registered verdict.
#   .venv/bin/python paper/analysis/margins.py      # paper/results/margins.json
# From the registered intervals only, nothing is rescored. For each margin m:
#   P1   PQ - FQ within [-m, +m], h = 10 and 25, lower bound (Campaign A)
#   P5   FA-egress - FQ lower end above -m, h = 10 and 25, both bounds (Campaign B)
#   P5 as first worded (equivalence within [-m, +m]), for information
# A rule holds only if both intervals satisfy it (score.holds). The critical
# margin is the smallest at which an entry holds: the largest |interval end|
# for equivalence (inclusive), minus the lowest lower end for
# non-inferiority (strict: it holds for any larger margin).
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as K  # noqa: E402

MARGINS = (0.03, 0.05, 0.10)
SECONDARY = [st['name'] for st in K.S.SETTINGS if st['name'] != 'primary']
# prediction -> (campaign, contrast, kind, bounds judged)
JUDGED = {'P1': ('A', 'PQ-FQ', 'within', ('lo',)), 'P5': ('B', 'FAe-FQ', 'noninferior', ('lo', 'hi')),
          'P5 as first worded': ('B', 'FAe-FQ', 'within', ('lo',))}


def holds(iv, kind, m):
    return K.S.holds(iv, (kind, m))


def critical_margin(iv, kind):
    """Smallest margin at which the rule holds for this entry (None without
    both intervals). Equivalence: max |end|; non-inferiority: max(0, -lowest
    lower end), strict."""
    if iv['boot'] is None or iv['t'] is None:
        return None
    ends = list(iv['boot']) + list(iv['t'])
    if kind == 'within':
        return max(abs(x) for x in ends)
    return max(0.0, -min(iv['boot'][0], iv['t'][0]))


def entries(res, contrast, bounds):
    """{'10': iv, '25': iv, '10 hi': ...} of the judged setting(s)."""
    out = {}
    for b in bounds:
        st = res['result']['settings'][K.S.BOUND_SETTING[b]]
        for h in ('10', '25'):
            out[h if b == 'lo' else '%s %s' % (h, b)] = st[h]['contrasts'][contrast]
    return out


def strip(iv):
    return {k: iv[k] for k in ('n', 'mean', 'boot', 't')}


def main():
    res = {c: K.load_json(K.M5_RESULT[c]) for c in 'AB'}
    out = dict(K.provenance('paper/analysis/margins.py', list(K.M5_RESULT.values())),
               margins=list(MARGINS), registered_margin=K.S.MARGIN, predictions={}, secondary={})
    for name, (camp, contrast, kind, bounds) in JUDGED.items():
        ent = entries(res[camp], contrast, bounds)
        p = {'campaign': camp, 'contrast': contrast, 'rule': kind, 'entries': {}, 'by_margin': {}}
        for k, iv in ent.items():
            p['entries'][k] = dict(strip(iv), critical_margin=critical_margin(iv, kind))
        for m in MARGINS:
            by = {k: holds(iv, kind, m) for k, iv in ent.items()}
            p['by_margin'][str(m)] = {'entries': by, 'verdict': 'PASS' if all(by.values()) else 'FAIL'}
        crit = [e['critical_margin'] for e in p['entries'].values()]
        p['critical_margin'] = None if None in crit else max(crit)
        out['predictions'][name] = p
        log_line = ', '.join('%s %s' % (m, p['by_margin'][str(m)]['verdict']) for m in MARGINS)
        K.log('%s: %s; holds from margin %.4f' % (name, log_line, p['critical_margin']))
    # Secondary settings: each changes one thing against the primary one.
    # The upper bound is not secondary for P5: it is judged there.
    for name, (camp, contrast, kind, bounds) in JUDGED.items():
        if name == 'P5 as first worded':
            continue
        sec = {}
        for st in SECONDARY:
            if st == K.S.BOUND_SETTING['hi'] and 'hi' in bounds:
                continue
            for h in ('10', '25'):
                iv = res[camp]['result']['settings'][st][h]['contrasts'][contrast]
                sec['%s, h=%s' % (st, h)] = dict(strip(iv), critical_margin=critical_margin(iv, kind),
                                                 holds={str(m): holds(iv, kind, m) for m in MARGINS})
        out['secondary'][name] = {'entries': sec, 'holding': {
            str(m): sum(e['holds'][str(m)] for e in sec.values()) for m in MARGINS}, 'of': len(sec)}
    K.write_result('margins', out)


if __name__ == '__main__':
    main()
