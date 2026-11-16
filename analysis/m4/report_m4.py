#!/usr/bin/env python3
# Milestone 4 report material, from the result files only.
#   .venv/bin/python analysis/m4/report_m4.py
# Reads data/m4-test.json (the single test evaluation) and writes
#   report/m4_verdicts.tex   the verdicts, comparison by comparison
#   report/m4_results.tex    the pooled 2 x 2 table at h = 10 and h = 25
#   report/m4-ceiling.png    ceiling of the lag-adjusted recall against h
#   report/m4-leads.png      lead after lag, distribution per predictor and cell
#   report/m4-burst.png      one burst in the four cells (reads that seed's two CSVs)
#   data/m4-report.json      the numbers the report's text quotes: ranges over
#                            bounds and onset versions, and the exploratory
#                            check without given seeds
# Nothing here changes a result. The check without seeds is exploratory: it was
# not pre-registered and is marked so wherever it is written.
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import cells as C  # noqa: E402
import crossval as CV  # noqa: E402
import evaluate_m4 as E  # noqa: E402

TEST = 'data/m4-test.json'
OUT = 'data/m4-report.json'
REPORT = 'report'
WITHOUT = (101, 119)        # the two fifo test runs that hold nearly all of fifo's stall time
BURST_SEED = 111            # the lowest test seed with no stall in either run
BLUE, ORANGE, GRID, INK, MUTED = '#2a78d6', '#eb6834', '#e1e0d9', '#0b0b0b', '#898781'
LABEL = {'ewma_slope': 'EWMA+slope', 'holt': 'Holt', 'lgbm': 'LightGBM'}


# ---- comparisons ------------------------------------------------------------

def select(comps, hyp, **tags):
    return [r for r in comps if r['hypothesis'] == hyp and all(r.get(k) == v for k, v in tags.items())]


def span(rows):
    """Several comparisons as one cell: the range of their mean differences and
    the envelope of their intervals. The cell is supported only if every
    comparison is, which is when the envelope excludes 0 on the hypothesised side."""
    if not rows:
        raise ValueError('no comparison selected')
    return {'mean': [min(r['mean'] for r in rows), max(r['mean'] for r in rows)],
            'ci': [min(r['ci'][0] for r in rows), max(r['ci'][1] for r in rows)],
            'supported': all(r['supported'] for r in rows), 'comparisons': len(rows),
            'n': min(r['n'] for r in rows)}


def without(comp, seeds):
    """The comparison's bootstrap interval again, with the given seeds left out."""
    drop = {str(s) for s in seeds}
    return E.paired_ci({s: v for s, v in comp['per_seed'].items() if s not in drop}, comp['side'])


# ---- LaTeX ------------------------------------------------------------------

def sg(x, nd=3):
    return '$%+.*f$' % (nd, x)


def parts(s, nd=3):
    """(range of the means, envelope of the intervals) as LaTeX."""
    lo, hi = sg(s['mean'][0], nd), sg(s['mean'][1], nd)
    return (lo if lo == hi else '%s to %s' % (lo, hi), '[%s, %s]' % (sg(s['ci'][0], nd), sg(s['ci'][1], nd)))


def bold(text, yes):
    return r'\textbf{\boldmath %s}' % text if yes else text


def cell(s, nd=3):
    return bold('%s %s' % parts(s, nd), s['supported'])


def verdict_label(name):
    """'H2 (prio, h = 10)' -> 'H2, prio, $h=10$'."""
    head, tail = name.rstrip(')').split(' (')
    return '%s, %s' % (head.replace('>=', r'$\geq$').replace('%', r'\%'), tail.replace('h = ', '$h=') + '$')


def verdict_table(res):
    comps, share = res['comparisons'], res['pq_in_time_share']
    P = CV.PREDICTORS
    lines = [r'\begin{tabular}{@{}lccc@{}}', r'\toprule',
             r'Comparison (hypothesised sign) & %s \\' % ' & '.join(LABEL[p] for p in P), r'\midrule']

    def head(name):
        v = res['verdicts'][name]
        by = v.get('per_predictor')
        per = '' if by is None else ' (%s)' % ', '.join('%s: %s' % (LABEL[p], 'yes' if by[p] else 'no') for p in P)
        if len(lines) > 4:
            lines.append(r'\addlinespace')
        lines.append(r'\multicolumn{4}{@{}l}{\textit{%s: %s}%s} \\' % (
            verdict_label(name), 'supported' if v['supported'] else 'not supported', per))

    def per_pred(text, hyp, nd=3, **tags):
        # Two table rows per comparison: the means, then the intervals.
        sp = [span(select(comps, hyp, predictor=p, **tags)) for p in P]
        for k, label in ((0, r'\quad ' + text), (1, '')):
            lines.append('%s & %s \\\\' % (label, ' & '.join(bold(parts(x, nd)[k], x['supported']) for x in sp)))

    def one(text, hyp, **tags):
        lines.append(r'\quad %s & \multicolumn{3}{c}{%s} \\' % (text, cell(span(select(comps, hyp, **tags)))))

    h10, h25 = CV.PRIMARY_H, CV.ACROSS_H
    head('H1 ceiling (h = %d)' % h10)
    one(r'ceiling share, prio $-$ fifo ($>0$)', 'H1 ceiling', h=h10)
    head('H1 PQ in-time share >= 50%% (h = %d)' % h10)
    vals = []
    for p in P:
        lo, hi = sorted(share[str(h10)][p].values())
        text = '%.3f to %.3f' % (lo, hi)
        vals.append(r'\textbf{%s}' % text if lo >= 0.5 else text)
    lines.append(r'\quad pooled in-time share of PQ ($\geq 0.5$) & %s \\' % ' & '.join(vals))
    head('H1 predictors (h = %d)' % h25)
    per_pred(r'lag-adjusted F1, PQ $-$ FQ ($>0$)', 'H1 predictors', what='lag_f1, PQ - FQ')
    per_pred(r'in-time share, PQ $-$ FQ ($>0$)', 'H1 predictors', what='in_time_share, PQ - FQ')
    for mode, h in E.WITHIN:
        head('H2 (%s, h = %d)' % (mode, h))
        per_pred(r'median lead after lag (ms), arrival $-$ queue ($>0$)', 'H2', 1, transport=mode, h=h,
                 what='lead_after_lag_ms, arrival-side - queue-side')
        per_pred(r'lag-adjusted precision, arrival $-$ queue ($<0$)', 'H2', transport=mode, h=h,
                 what='lag_precision, arrival-side - queue-side')
    for mode, h in E.WITHIN:
        head('H3 (%s, h = %d)' % (mode, h))
        one(r'F1 gain of LightGBM over the better baseline, arrival $-$ queue ($>0$)', 'H3', transport=mode, h=h)
    head('H4 (h = %d)' % h25)
    per_pred(r'lag-adjusted F1, (PA $-$ PQ) $-$ (FA $-$ FQ) ($>0$)', 'H4')
    lines += [r'\bottomrule', r'\end{tabular}']
    return '\n'.join(lines) + '\n'


def results_table(res, bound='lo'):
    f = lambda v, p='%.3f': '--' if v is None else p % v
    lines = [r'\begin{tabular}{@{}llcccccccc@{}}', r'\toprule',
             r'Cell & Predictor & Prec. & Rec. & F1 & F1 (upper) & In time & Lead (ms) & Alarms/min & Episodes/min \\']
    for h in (CV.PRIMARY_H, CV.ACROSS_H):
        lines += [r'\midrule', r'\multicolumn{10}{@{}l}{\textit{$h=%d$ samples (%d ms)}} \\' % (h, 2 * h)]
        na = [c for c, (mode, _) in {**CV.CELLS, **CV.ABLATION}.items()
              if CV.not_applicable(mode, h) and h in E.horizons_of(c)]
        for group in (('FQ',), ('FA', 'FA-rate')):
            cs = [c for c in group if c in na]
            if cs:
                c0 = res['ceiling']['fifo'][str(h)][bound]
                lines.append(r'%s & all & \multicolumn{8}{l}{%s; ceiling %d of %d bursts} \\' % (
                    ', '.join(cs), CV.NA, c0['warnable'], c0['bursts']))
        for cell_, (mode, _) in {**CV.CELLS, **CV.ABLATION}.items():
            if cell_ in na or h not in E.horizons_of(cell_):
                continue
            for i, pred in enumerate(E.predictors_of(cell_)):
                r = res['pooled'][cell_][pred][str(h)]['own']
                lo, hi = r[bound], r['hi' if bound == 'lo' else 'lo']
                lines.append('%s & %s & %s & %s & %s & %s & %s & %s & %.0f & %.1f \\\\' % (
                    cell_ if i == 0 else '', LABEL[pred], f(lo['lag_precision']), f(lo['lag_recall']),
                    f(lo['lag_f1']), f(hi['lag_f1']), f(lo['in_time_share']),
                    f(lo['lead_after_lag_ms'].get('median'), '%.1f'), lo['alarms_per_min'], lo['episodes_per_min']))
    lines += [r'\bottomrule', r'\end{tabular}']
    return '\n'.join(lines) + '\n'


# ---- numbers quoted in the text ---------------------------------------------

def numbers(res):
    comps, P = res['comparisons'], CV.PREDICTORS
    rng = lambda xs: [min(xs), max(xs)]
    pooled = lambda c, p, h, key, name='own': [res['pooled'][c][p][str(h)][name][b][key] for b in C.BOUNDS]
    out = {'source': TEST, 'frozen_commit': res['frozen_commit'], 'seeds': res['seeds']}
    out['ceiling'] = {k: {h: {b: [v['warnable'], v['bursts']] for b, v in by.items()} for h, by in hs.items()}
                      for k, hs in res['ceiling'].items()}
    out['ceiling_difference'] = {str(h): span(select(comps, 'H1 ceiling', h=h)) for h in C.HORIZONS}
    out['pq_h10'] = {p: {k: rng(pooled('PQ', p, CV.PRIMARY_H, k)) for k in ('in_time_share', 'lag_recall', 'lag_f1')}
                     for p in P}
    out['pooled_ranges_h25'] = {c: {k: rng([x for p in P for x in pooled(c, p, CV.ACROSS_H, k)])
                                    for k in ('lag_precision', 'lag_recall', 'lag_f1', 'in_time_share')}
                                for c in CV.CELLS}
    out['fq_shifted_lag_f1_h25'] = rng([x for p in P for x in pooled('FQ', p, CV.ACROSS_H, 'lag_f1', 'shifted')])
    out['h1_predictors'] = {key: dict({p: span(select(comps, 'H1 predictors', predictor=p, what='%s, PQ - FQ' % key))
                                       for p in P}, all=span(select(comps, 'H1 predictors', what='%s, PQ - FQ' % key)))
                            for key in ('lag_f1', 'in_time_share')}
    out['h2'] = {'%s h=%d' % (m, h): {key: {p: span(select(comps, 'H2', transport=m, h=h, predictor=p,
                                                           what='%s, arrival-side - queue-side' % key)) for p in P}
                                      for key in ('lead_after_lag_ms', 'lag_precision')} for m, h in E.WITHIN}
    out['h3'] = {'%s h=%d' % (m, h): span(select(comps, 'H3', transport=m, h=h)) for m, h in E.WITHIN}
    out['h4'] = dict({p: span(select(comps, 'H4', predictor=p)) for p in P}, all=span(select(comps, 'H4')))
    out['arrival_minus_queue_lag_f1_h25'] = {
        m: rng([a - q for p in P for a, q in zip(pooled(E.CELL_OF[m, 'arrival'], p, CV.ACROSS_H, 'lag_f1'),
                                                 pooled(E.CELL_OF[m, 'queue'], p, CV.ACROSS_H, 'lag_f1'))])
        for m in ('fifo', 'prio')}
    out['ablation_lag_f1'] = {'%s h=%d' % (c, h): {'rate_only': pooled(c, 'lgbm', h, 'lag_f1'),
                                                   'with_virtual_backlog': pooled(c[:2], 'lgbm', h, 'lag_f1')}
                              for c in CV.ABLATION for h in E.horizons_of(c) if not CV.not_applicable(CV.ABLATION[c][0], h)}
    sh = list(res['onset_shift_ms'].values())
    out['onset_shift_ms'] = {'min': min(sh), 'median': float(np.median(sh)), 'max': max(sh)}
    st = res['stalls']
    out['stalls'] = {'by_mode': st['by_mode'], 'fifo_minus_prio': {k: st['fifo_minus_prio'][k] for k in ('mean', 'ci', 'n')},
                     'clearly_more_in': st['fifo_minus_prio']['clearly_more_in'],
                     'per_run_ms': {'%s-%d' % (r['mode'], r['seed']): r['stall_ms'] for r in st['runs']}}
    # Exploratory, not pre-registered: the comparisons across transports again
    # without the seeds whose fifo runs hold nearly all of fifo's stall time.
    rows = []
    for r in comps:
        if r['hypothesis'] in ('H1 predictors', 'H4') or (r['hypothesis'] == 'H1 ceiling' and r['h'] == CV.PRIMARY_H):
            w = without(r, WITHOUT)
            rows.append(dict({k: r[k] for k in ('hypothesis', 'what', 'h', 'bound', 'predictor', 'fifo_onsets') if k in r},
                             all_seeds={'mean': r['mean'], 'ci': r['ci'], 'supported': r['supported']}, **w))
    flips = [r for r in rows if r['supported'] != r['all_seeds']['supported']]
    grp = lambda hyp, what=None: [r for r in rows if r['hypothesis'] == hyp and (what is None or r['what'] == what)]
    sp = lambda rs: {'mean': rng([r['mean'] for r in rs]), 'ci': [min(r['ci'][0] for r in rs), max(r['ci'][1] for r in rs)],
                     'supported': all(r['supported'] for r in rs)}
    out['without_seeds'] = {
        'exploratory': True, 'seeds': list(WITHOUT), 'seeds_left': len(res['seeds']) - len(WITHOUT),
        'fifo_stall_ms_in_these_seeds': sum(r['stall_ms'] for r in st['runs'] if r['mode'] == 'fifo' and r['seed'] in WITHOUT),
        'summary': {'H1 ceiling h=10': sp(grp('H1 ceiling')),
                    'H1 predictors lag_f1': sp(grp('H1 predictors', 'lag_f1, PQ - FQ')),
                    'H1 predictors in_time_share': {p: sp([r for r in grp('H1 predictors', 'in_time_share, PQ - FQ')
                                                           if r['predictor'] == p]) for p in P},
                    'H4': sp(grp('H4'))},
        'comparisons_whose_support_changes': flips, 'comparisons': rows}
    per = res['per_seed']
    out['without_seeds']['fq_lgbm_h25_lo_in_these_seeds'] = {
        str(s): {k: per['FQ|lgbm|%d|own|lo' % CV.ACROSS_H][str(s)][k] for k in ('in_time_share', 'lag_f1')} for s in WITHOUT}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--no-figures', action='store_true')
    a = ap.parse_args()
    with open(TEST) as f:
        res = json.load(f)
    for name, tex in (('m4_verdicts.tex', verdict_table(res)), ('m4_results.tex', results_table(res))):
        with open(os.path.join(REPORT, name), 'w') as f:
            f.write(tex)
    num = numbers(res)
    if a.no_figures:
        # Keep what the last drawing of the burst figure recorded.
        if os.path.exists(OUT):
            with open(OUT) as f:
                old = json.load(f)
            if 'burst_figure' in old:
                num['burst_figure'] = old['burst_figure']
    else:
        import figures_m4
        figures_m4.fig_ceiling(res, os.path.join(REPORT, 'm4-ceiling.png'))
        figures_m4.fig_leads(res, os.path.join(REPORT, 'm4-leads.png'))
        num['burst_figure'] = figures_m4.fig_burst(BURST_SEED, os.path.join(REPORT, 'm4-burst.png'))
    with open(OUT, 'w') as f:
        json.dump(num, f, indent=1)
    print('wrote %s, %s/m4_verdicts.tex, %s/m4_results.tex%s' % (
        OUT, REPORT, REPORT, '' if a.no_figures else ', %s/m4-{ceiling,leads,burst}.png' % REPORT))


if __name__ == '__main__':
    main()
