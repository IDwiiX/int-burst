#!/usr/bin/env python3
# Material for the final report, from committed result files only.
#   .venv/bin/python analysis/m5/report_m5.py
# Reads (INPUTS)
#   data/m3-deadline.json      Milestone 3: in-time shares, recorded deadline and
#                              corrected one (the recompute is exploratory)
#   data/m4-explore.json       Milestone 4: information age, in-hand rescoring (exploratory)
#   data/m4-test.json          Milestone 4: the registered test evaluation
#   data/m5-result.json        Milestone 5, campaign A (pre-registered)
#   data/m5b-result.json       Milestone 5, campaign B (pre-registered)
#   data/m5b{,-cal2}-calibration.json, data/m5b{,-cal2}-seed200.json   seed 200
# Writes (TABLES) report/m3_deadline.tex, m4_age.tex, m4_inhand.tex,
# m5_predictions.tex, m5_secondary.tex, and data/m5-report.json: the numbers
# the report's text quotes, each group labelled 'pre-registered' (the analysis
# was committed before the data it reports were read) or 'exploratory'
# (decided after). It fits, chooses and changes nothing.
import glob
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import score as S  # noqa: E402

INPUTS = ['data/m3-deadline.json', 'data/m4-explore.json', 'data/m4-test.json', 'data/m5-result.json',
          'data/m5b-result.json', 'data/m5b-calibration.json', 'data/m5b-cal2-calibration.json',
          'data/m5b-seed200.json', 'data/m5b-cal2-seed200.json']
TABLES = ['m3_deadline.tex', 'm4_age.tex', 'm4_inhand.tex', 'm5_predictions.tex', 'm5_secondary.tex']
REPORT = 'report'
OUT = 'data/m5-report.json'
PRE, EXP = 'pre-registered', 'exploratory'

M3_MODELS = ['threshold', 'ewma_slope', 'logreg', 'lgbm', 'gru']
LABEL = {'threshold': 'threshold', 'ewma_slope': 'EWMA+slope', 'logreg': 'logistic', 'lgbm': 'LightGBM',
         'gru': 'GRU', 'holt': 'Holt'}
M4_PREDS = ['ewma_slope', 'holt', 'lgbm']
SETTING_ORDER = [s['name'] for s in S.SETTINGS]           # 'primary' first
SETTING_TEX = {'primary': 'primary', 'upper bound': 'upper bound', 'strict deadline': 'strict deadline',
               'EWMA+slope': 'EWMA+slope', 'Holt': 'Holt', 'lead >= 2 ms': r'lead $\geq$ 2\,ms',
               'lead >= 5 ms': r'lead $\geq$ 5\,ms'}
CONTRAST_TEX = {'PQ-FQ': r'PQ $-$ FQ', 'FA-FQ': r'FA $-$ FQ', 'P3': r'(FQ $-$ FA) $-$ (PA $-$ PQ)',
                None: r'age, FA $-$ FQ (ms)', 'FAe-FQ': r'FA-egress $-$ FQ', 'FAe-FA': r'FA-egress $-$ FA'}


def load(path):
    with open(path) as f:
        return json.load(f)


# ---- formatting --------------------------------------------------------------------

def raw(x, nd=3, sign=True):
    """x with nd decimals; a negative x keeps its minus sign even when it rounds to 0."""
    s = '%.*f' % (nd, abs(x))
    return ('-' if x < 0 else '+' if sign else '') + s


def num(x, nd=3, sign=True):
    return '--' if x is None else '$%s$' % raw(x, nd, sign)


def ci(c, nd=3):
    return '--' if c is None else '$[%s, %s]$' % (raw(c[0], nd), raw(c[1], nd))


def pct(x):
    return '--' if x is None else '%d\\%%' % int(100 * x + 0.5)


def f3(x):
    return '--' if x is None else '%.3f' % x


# ---- intervals ---------------------------------------------------------------------

def envelope(iv):
    """[smallest lower end, largest upper end] of the bootstrap and t-based intervals."""
    if iv.get('boot') is None or iv.get('t') is None:
        return None
    return [min(iv['boot'][0], iv['t'][0]), max(iv['boot'][1], iv['t'][1])]


def leaves(iv, m):
    """Not both intervals inside [-m, +m] (the ends included, as for P1)."""
    e = envelope(iv)
    return e is None or not (-m <= e[0] and e[1] <= m)


def lower_at_most(iv, x):
    """Some interval's lower end is not above x (a strict 'above x' rule fails)."""
    e = envelope(iv)
    return e is None or e[0] <= x


def upper_at_least(iv, x):
    """Some interval's upper end is not below x (a strict 'below x' rule fails)."""
    e = envelope(iv)
    return e is None or e[1] >= x


def flagged(res, contrast, test, skip=('primary',)):
    """[(setting, h)] of the secondary settings where test(intervals) is true."""
    return [(s, h) for s in SETTING_ORDER if s in res['settings'] and s not in skip
            for h in ('10', '25') if h in res['settings'][s] and test(res['settings'][s][h]['contrasts'][contrast])]


# ---- Milestone 3 -------------------------------------------------------------------

def m3_rows(d):
    rows = {}
    for part in ('train', 'test'):
        for r in d['parts'][part]['rows']:
            rows[part, r['model'], r['h']] = r
    return rows


def m3_deadline_table(d):
    rows = m3_rows(d)
    L = ['% Milestone 3, data/m3-deadline.json. "recorded": the in-time share and lag-adjusted F1 of the',
         '% frozen protocol (pre-registered: committed before the test runs were read). "strict" and',
         '% "egress": the corrected deadline, lower offset bound (exploratory recompute).',
         r'\begin{tabular}{@{}lrcccccccc@{}}', r'\toprule',
         r' & & \multicolumn{3}{c}{Training runs: in time} & \multicolumn{3}{c}{Test runs: in time}'
         r' & \multicolumn{2}{c}{Test runs: lag-adj.\ F1} \\',
         r'\cmidrule(lr){3-5} \cmidrule(lr){6-8} \cmidrule(lr){9-10}',
         r'Predictor & $h$ & recorded & strict & egress & recorded & strict & egress & recorded & egress \\',
         r'\midrule']
    for i, h in enumerate((5, 10, 25)):
        if i:
            L.append(r'\midrule')
        for m in M3_MODELS:
            tr, te = rows['train', m, h], rows['test', m, h]
            L.append('%s & %d & %s & %s & %s & %s & %s & %s & %s & %s \\\\' % (
                LABEL[m], h, pct(tr['old']['in_time_share_predicted']), pct(tr['new']['strict']['in_time_share_predicted']),
                pct(tr['new']['lo']['in_time_share_predicted']), pct(te['old']['in_time_share_predicted']),
                pct(te['new']['strict']['in_time_share_predicted']), pct(te['new']['lo']['in_time_share_predicted']),
                f3(te['old']['lag_f1']), f3(te['new']['lo']['lag_f1'])))
    L += [r'\bottomrule', r'\end{tabular}']
    return '\n'.join(L) + '\n'


def m3_numbers(d):
    rows = m3_rows(d)
    out = {'label': EXP, 'note': 'recorded values are pre-registered (Milestone 3 frozen protocol) and reproduced '
                                 'by the recompute; strict/lo/hi are the exploratory corrected deadline',
           'reproduces_recorded': all(r['reproduces_recorded'] for r in rows.values()),
           'offset_bounds_apart_ms': {p: d['parts'][p]['offset_bounds_apart_ms'] for p in ('train', 'test')},
           'max_hi_minus_lo_in_time': max(r['new']['hi']['in_time_share_predicted'] - r['new']['lo']['in_time_share_predicted']
                                          for r in rows.values()),
           'rows': {}}
    for (part, m, h), r in sorted(rows.items(), key=lambda kv: (kv[0][0], kv[0][2], M3_MODELS.index(kv[0][1]))):
        out['rows']['%s %s h=%d' % (part, m, h)] = {
            'in_time_recorded': r['old']['in_time_share_predicted'],
            'in_time_strict': r['new']['strict']['in_time_share_predicted'],
            'in_time_egress_lo': r['new']['lo']['in_time_share_predicted'],
            'in_time_egress_hi': r['new']['hi']['in_time_share_predicted'],
            'lag_f1_recorded': r['old']['lag_f1'], 'lag_f1_egress_lo': r['new']['lo']['lag_f1'],
            'lag_f1_strict': r['new']['strict']['lag_f1'], 'f1_send_index': r['old']['f1_send_index'],
            'lead_ms_egress_lo': r['new']['lo']['lead_ms_median']}
    for part in ('train', 'test'):
        for h in (5, 10, 25):
            lo = [rows[part, m, h]['new']['lo']['in_time_share_predicted'] for m in M3_MODELS]
            st = [rows[part, m, h]['new']['strict']['in_time_share_predicted'] for m in M3_MODELS]
            out['%s h=%d egress_lo range' % (part, h)] = [min(lo), max(lo)]
            out['%s h=%d strict range' % (part, h)] = [min(st), max(st)]
    return out


# ---- Milestone 4 -------------------------------------------------------------------

AGE_READ = {'FQ': "the probe's egress", 'PQ': "the last data packet's egress", 'FA': "the probe's ingress",
            'PA': "the probe's ingress"}


def m4_age_table(e):
    L = ['% Milestone 4, data/m4-explore.json (exploratory): age of the newest reading in hand at the onset, ms.',
         r'\begin{tabular}{@{}llccccr@{}}', r'\toprule',
         r' & & \multicolumn{2}{c}{Lower bound} & \multicolumn{2}{c}{Upper bound} & \\',
         r'\cmidrule(lr){3-4} \cmidrule(lr){5-6}',
         r'Cell & Reading taken at & median & p90 & median & p90 & Bursts \\', r'\midrule']
    for c in ('FQ', 'PQ', 'FA', 'PA'):
        a = e['information_age_ms'][c]
        L.append('%s & %s & %.1f & %.1f & %.1f & %.1f & %d \\\\' % (
            c, AGE_READ[c], a['lo']['median'], a['lo']['p90'], a['hi']['median'], a['hi']['p90'], a['lo']['n']))
    L += [r'\bottomrule', r'\end{tabular}']
    return '\n'.join(L) + '\n'


def inhand_best(e, cell, pred, h):
    """The in-hand setting that Milestone 5 then froze: thresholds chosen again
    under the in-hand scorer; LightGBM also fitted on the in-hand target."""
    return e['in_hand_clock'][cell][pred][str(h)]['retargeted' if pred == 'lgbm' else 'rechosen']['lo']


def m4_inhand_table(e, t):
    L = ['% Milestone 4, 10 test seeds, lower offset bound, pooled. "registered": data/m4-test.json',
         '% (pre-registered scorer, anchored at the send time). The other columns: data/m4-explore.json',
         '% (exploratory scorer, anchored at the time the report is in hand).',
         r'\begin{tabular}{@{}llcccccccc@{}}', r'\toprule',
         r' & & \multicolumn{6}{c}{$h=25$ (50\,ms)} & \multicolumn{2}{c}{$h=10$ (20\,ms)} \\',
         r'\cmidrule(lr){3-8} \cmidrule(lr){9-10}',
         r' & & \multicolumn{2}{c}{registered} & \multicolumn{2}{c}{in hand, same thr.}'
         r' & \multicolumn{2}{c}{in hand, re-chosen} & \multicolumn{2}{c}{in hand, re-chosen} \\',
         r'\cmidrule(lr){3-4} \cmidrule(lr){5-6} \cmidrule(lr){7-8} \cmidrule(lr){9-10}',
         r'Cell & Predictor & Prec. & F1 & Prec. & F1 & Prec. & F1 & Prec. & F1 \\', r'\midrule']
    for i, c in enumerate(('FQ', 'FA', 'PQ', 'PA')):
        if i:
            L.append(r'\midrule')
        for j, p in enumerate(M4_PREDS):
            reg = t['pooled'][c][p]['25']['own']['lo']
            fr = e['in_hand_clock'][c][p]['25']['frozen']['lo']
            b25, b10 = inhand_best(e, c, p, 25), inhand_best(e, c, p, 10)
            L.append('%s & %s & %s & %s & %s & %s & %s & %s & %s & %s \\\\' % (
                c if j == 0 else '', LABEL[p], f3(reg['lag_precision']), f3(reg['lag_f1']), f3(fr['precision']),
                f3(fr['f1']), f3(b25['precision']), f3(b25['f1']), f3(b10['precision']), f3(b10['f1'])))
    L += [r'\bottomrule', r'\end{tabular}']
    return '\n'.join(L) + '\n'


def m4_numbers(e, t):
    con = {}
    for c in e['in_hand_contrasts']:
        if c['bound'] == 'lo':
            con['%s h=%d %s %s' % (c['predictor'], c['h'], c['setting'], c['what'])] = {
                'mean': c['mean'], 'ci': c['ci'], 'n': c['n']}
    reg = {'%s %s h=%s' % (c, p, h): {k: t['pooled'][c][p][h]['own']['lo'][k] for k in ('lag_precision', 'lag_f1', 'in_time_share')}
           for c in ('FQ', 'FA', 'PQ', 'PA') for p in M4_PREDS for h in t['pooled'][c][p] if h in ('10', '25')}
    inh = {}
    for c in ('FQ', 'FA', 'PQ', 'PA'):
        for p in M4_PREDS:
            for h in ('10', '25'):
                for s, v in e['in_hand_clock'][c][p][h].items():
                    if v is not None:
                        inh['%s %s h=%s %s' % (c, p, h, s)] = {k: v['lo'][k] for k in ('precision', 'recall', 'f1')}
    return {'label': EXP, 'note': 'registered = pre-registered Milestone 4 scorer; everything else exploratory',
            'information_age_ms': e['information_age_ms'], 'registered_lo': reg, 'in_hand_lo': inh,
            'in_hand_contrasts_lo': con}


# ---- Milestone 5 -------------------------------------------------------------------

RULE_TEX = {'within': r'inside $[-0.05, +0.05]$', 'below': 'below 0', 'noninferior': r'lower end $> -0.05$'}


def rule_tex(rule):
    kind, x = rule
    if kind == 'above':
        return r'above 10\,ms' if x == S.AGE_MS else 'above 0'
    return RULE_TEX[kind]


def m5_predictions_table(a, b):
    L = ['% Milestone 5, data/m5-result.json (campaign A) and data/m5b-result.json (campaign B):',
         '% the pre-registered predictions, LightGBM on the in-hand clock, per-seed paired differences.',
         r'\begin{tabular}{@{}llllrrcccll@{}}', r'\toprule',
         r'Pred. & Contrast & Rule & Bound & $h$ & $n$ & Mean & Bootstrap 95\% & $t$-based 95\% & Result & Verdict \\',
         r'\midrule']
    first = True
    for name, (camp, contrast, rule, bounds) in S.PREDICTIONS.items():
        p = (a if camp == 'A' else b)['predictions'][name]
        if not first:
            L.append(r'\midrule')
        first = False
        if contrast is None:
            iv = p['intervals']
            entries = [('lower', '--', iv, p['verdict'] == 'PASS' and 'holds' or 'does not hold')]
            nd = 2
        else:
            entries = [('upper' if k.endswith('hi') else 'lower', k.split()[0], iv, p['by_h'][k])
                       for k, iv in p['intervals'].items()]
            nd = 3
        for i, (bound, h, iv, result) in enumerate(entries):
            L.append('%s & %s & %s & %s & %s & %d & %s & %s & %s & %s & %s \\\\' % (
                '%s (%s)' % (name, camp) if i == 0 else '', CONTRAST_TEX[contrast] if i == 0 else '',
                rule_tex(rule) if i == 0 else '', bound, h, iv['n'], num(iv['mean'], nd), ci(iv['boot'], nd),
                ci(iv['t'], nd), result, r'\textbf{%s}' % p['verdict'] if i == 0 else ''))
    L += [r'\bottomrule', r'\end{tabular}']
    return '\n'.join(L) + '\n'


SECONDARY = [('A', 'PQ-FQ', lambda iv: leaves(iv, S.MARGIN)), ('A', 'FA-FQ', lambda iv: upper_at_least(iv, 0.0)),
             ('B', 'FAe-FQ', lambda iv: lower_at_most(iv, 0.0)), ('B', 'FAe-FA', None)]


def m5_secondary_table(a, b):
    L = ['% Milestone 5, pre-registered secondary analyses (reported, no verdict): mean of the per-seed',
         '% differences and the envelope of the bootstrap and t-based 95% intervals. Mark: the rule the',
         '% primary setting judges does not hold here (PQ-FQ outside +-0.05; FA-FQ not below 0; FA-egress',
         '% - FQ not above 0, the P5b rule). FA-egress - FA has no rule.',
         r'\begin{tabular}{@{}lrcccc@{}}', r'\toprule',
         r' & & \multicolumn{2}{c}{Campaign A} & \multicolumn{2}{c}{Campaign B} \\',
         r'\cmidrule(lr){3-4} \cmidrule(lr){5-6}',
         r'Setting & $h$ & PQ $-$ FQ & FA $-$ FQ & FA-egress $-$ FQ & FA-egress $-$ FA \\', r'\midrule']
    for i, s in enumerate(SETTING_ORDER):
        if i:
            L.append(r'\midrule' if i == 1 else r'\addlinespace[2pt]')
        for h in ('10', '25'):
            cells = []
            for camp, contrast, test in SECONDARY:
                iv = (a if camp == 'A' else b)['result']['settings'][s][h]['contrasts'][contrast]
                mark = r'$^\dagger$' if test is not None and test(iv) else ''
                cells.append('%s %s%s' % (num(iv['mean']), ci(envelope(iv)), mark))
            L.append('%s & %s & %s \\\\' % (SETTING_TEX[s] if h == '10' else '', h, ' & '.join(cells)))
    L += [r'\bottomrule', r'\end{tabular}']
    return '\n'.join(L) + '\n'


def clock_records():
    """Per Milestone 5 campaign: runs, runs with a clock change > 1 ms, largest change (from the .run records)."""
    out = {}
    for name, pat in (('seed 200, second attempt', 'data/m5b-cal2-*-200.run'), ('campaign B', 'data/m5b-*-2[3-5][0-9].run'),
                      ('campaign A', 'data/m5-*-2[0-2][0-9].run')):
        recs = [S.read_kv(p) for p in sorted(glob.glob(pat))]
        out[name] = {'runs': len(recs), 'runs_with_change': sum(int(r['clock_changes']) > 0 for r in recs),
                     'max_change_ms': max(float(r['clock_max_change_ms']) for r in recs),
                     'samples_min': min(int(r['clock_samples']) for r in recs)}
    gates = {}
    for p in sorted(glob.glob('data/m5*-clockgate-*.txt')):
        txt = open(p).read()
        gates[os.path.basename(p)] = {
            'pass': txt.startswith('clock gate: PASS'),
            'changes': int(re.search(r'changes above the limit: (\d+)', txt).group(1)),
            'largest_ms': float(re.search(r'largest change between samples: ([\d.]+) ms', txt).group(1))}
    return {'runs': out, 'gates': gates}


def m5_numbers(a, b):
    out = {}
    out['m5_predictions'] = {'label': PRE, 'A': a['predictions'], 'B': b['predictions'],
                             'kept': {'A': a['kept'], 'B': b['kept']}, 'excluded': {'A': a['excluded'], 'B': b['excluded']}}
    sec = {'label': PRE, 'note': 'pre-registered secondary analyses; the flags are a reading of them, made after'}
    sec['PQ-FQ leaves +-0.05'] = flagged(a['result'], 'PQ-FQ', lambda iv: leaves(iv, S.MARGIN))
    sec['FA-FQ not entirely below 0'] = flagged(a['result'], 'FA-FQ', lambda iv: upper_at_least(iv, 0.0))
    sec['P3 not entirely above 0'] = flagged(a['result'], 'P3', lambda iv: lower_at_most(iv, 0.0))
    sec['FAe-FQ lower end <= 0 (P5b rule fails)'] = flagged(b['result'], 'FAe-FQ', lambda iv: lower_at_most(iv, 0.0))
    sec['FAe-FQ lower end <= -0.05 (P5 rule fails)'] = flagged(b['result'], 'FAe-FQ', lambda iv: lower_at_most(iv, -S.MARGIN))
    sec['FAe-FA lower end <= 0'] = flagged(b['result'], 'FAe-FA', lambda iv: lower_at_most(iv, 0.0), skip=())
    fa = [b['result']['settings'][s][h]['contrasts']['FAe-FA'] for s in SETTING_ORDER for h in ('10', '25')]
    sec['FAe-FA mean range, all settings'] = [min(iv['mean'] for iv in fa), max(iv['mean'] for iv in fa)]
    sec['secondary intervals'] = {}
    for camp, contrast in (('A', 'PQ-FQ'), ('A', 'FA-FQ'), ('A', 'P3'), ('A', 'PA-FA'), ('A', 'PA-PQ'),
                           ('B', 'FAe-FQ'), ('B', 'FAe-FA')):
        for s in SETTING_ORDER:
            for h in ('10', '25'):
                iv = (a if camp == 'A' else b)['result']['settings'][s][h]['contrasts'][contrast]
                sec['secondary intervals']['%s %s h=%s %s' % (camp, contrast, h, s)] = dict(iv, envelope=envelope(iv))
    out['m5_secondary'] = sec
    # Amendment 2 replaced P5's equivalence rule before any data. What the
    # superseded rule (Amendment 1: lower bound, both horizons) gives on campaign B.
    lo = {h: b['predictions']['P5']['intervals'][h] for h in ('10', '25')}
    out['m5_superseded_equivalence'] = {'label': EXP, 'rule': ['within', S.MARGIN],
                                        'result': S.judge(lo, ('within', S.MARGIN))}
    pooled = {}
    for camp, r in (('A', a), ('B', b)):
        for cell, by in r['result']['pooled'].items():
            for pred, by_h in by.items():
                for h, row in by_h.items():
                    pooled['%s %s %s h=%s' % (camp, cell, pred, h)] = {
                        k: row['lo'][k] for k in ('precision', 'recall', 'f1', 'lead_ms_median', 'episodes_per_min')}
    out['m5_pooled'] = {'label': PRE, 'note': 'reported, no verdict', 'rows': pooled}
    out['m5_age'] = {'label': PRE, 'A': a['result']['age'], 'B': b['result']['age'],
                     'A age_diff_upper_bound': a['result']['age_diff_upper_bound']}
    out['m5_stalls'] = {'label': PRE, 'A': a['stalls'], 'B': b['stalls']}
    cal = {}
    for name, cpath, spath in (('first attempt', 'data/m5b-calibration.json', 'data/m5b-seed200.json'),
                               ('second attempt', 'data/m5b-cal2-calibration.json', 'data/m5b-cal2-seed200.json')):
        c, s = load(cpath), load(spath)
        cal[name] = {'checks': {x['check']: {'pass': x['pass'], 'detail': x['detail']} for x in c['checks']},
                     'offset_width_ms': {m: c[m]['offset_ns']['width_ms'] for m in ('fifo', 'prio')},
                     'egress_check': {m: {k: s[m][k] for k in ('within_1', 'within_2', 'max', 'probes')} for m in ('fifo', 'prio')},
                     'egress_check_pass': s['pass']}
    out['m5_seed200'] = {'label': PRE, 'note': 'the checks and pass rules were fixed in Amendment 1 before seed 200', **cal}
    out['m5_clock'] = dict(label=EXP, note='records written by the Amendment 3 fix; they decide nothing', **clock_records())
    return out


# ---- main --------------------------------------------------------------------------

def build():
    d, e, t = load('data/m3-deadline.json'), load('data/m4-explore.json'), load('data/m4-test.json')
    a, b = load('data/m5-result.json'), load('data/m5b-result.json')
    tex = {'m3_deadline.tex': m3_deadline_table(d), 'm4_age.tex': m4_age_table(e),
           'm4_inhand.tex': m4_inhand_table(e, t), 'm5_predictions.tex': m5_predictions_table(a, b),
           'm5_secondary.tex': m5_secondary_table(a, b)}
    numbers = {'labels': {PRE: 'the analysis, including its scoring, was committed before the data it reports '
                               'were read', EXP: 'decided after the data were seen'},
               'sources': INPUTS, 'm3_deadline': m3_numbers(d), 'm4_inhand': m4_numbers(e, t)}
    numbers.update(m5_numbers(a, b))
    return {'tex': tex, 'numbers': numbers}


def main():
    out = build()
    for name, text in out['tex'].items():
        with open(os.path.join(REPORT, name), 'w') as f:
            f.write(text)
    with open(OUT, 'w') as f:
        json.dump(out['numbers'], f, indent=1)
    print('wrote %s and %s' % (', '.join('%s/%s' % (REPORT, n) for n in out['tex']), OUT))


if __name__ == '__main__':
    main()
