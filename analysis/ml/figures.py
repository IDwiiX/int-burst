#!/usr/bin/env python3
# Milestone 3 figures, drawn from the result files only.
#   .venv/bin/python analysis/ml/figures.py
# Reads data/m3-test.json and data/m3-cv.json, writes data/m3-*.png:
#   m3-pr-curves       sample-level PR curves on the test runs, with operating points
#   m3-summary         F1 and in-time share against the horizon (report figure)
#   m3-f1-vs-h         event-based F1 against the horizon, all and stall-free bursts
#   m3-intime-vs-h     share of bursts warned in time after the telemetry lag
#   m3-lead-after-lag  distribution of the lead that is left after the lag
#   m3-importance      LightGBM gain and permutation importance (cross-validation)
# and for the report: report/m3_results.tex and report/m3_lag_results.tex (the
# two results tables, \input by report.tex) and copies of the two figures it uses.
import json
import shutil

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ORDER = ('threshold', 'ewma_slope', 'logreg', 'lgbm', 'gru')
LABEL = {'threshold': 'threshold', 'ewma_slope': 'EWMA+slope', 'logreg': 'logistic',
         'lgbm': 'LightGBM', 'gru': 'GRU'}
# Categorical palette slots 1-5, fixed per predictor (same blue/orange as analyze.py).
COLOR = {'threshold': '#2a78d6', 'ewma_slope': '#eb6834', 'logreg': '#1baf7a',
         'lgbm': '#eda100', 'gru': '#e87ba4'}
MARKER = {'threshold': 'o', 'ewma_slope': 's', 'logreg': '^', 'lgbm': 'D', 'gru': 'v'}
GRID, INK = '#e6e6e6', '#404040'
REPORT_FIGURES = ('m3-summary', 'm3-lead-after-lag')


def style(ax):
    ax.grid(color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.spines[['top', 'right']].set_visible(False)
    ax.tick_params(labelsize=8)


def rows_of(test, subset):
    return {(r['model'], r['h']): r for r in test['rows'] if r['subset'] == subset}


def present(test):
    have = {r['model'] for r in test['rows']}
    return [m for m in ORDER if m in have]


def fig_pr(test, path):
    hs, rows = test['horizons'], rows_of(test, 'all')
    fig, axes = plt.subplots(1, len(hs), figsize=(10, 3.4), sharey=True)
    for ax, h in zip(axes, hs):
        for m in present(test):
            r = rows[m, h]
            if m in test['pr_curves']:
                c = test['pr_curves'][m][str(h)]
                # Dots are the stored curve points: m3-test.json was thinned evenly
                # over thresholds, which leaves few points at low recall.
                ax.plot(c['recall'], c['precision'], color=COLOR[m], lw=1.2, marker='.', ms=3)
            # No alarms at all: precision is undefined, the legend entry stays.
            pt = ([r['sample_recall']], [r['precision']]) if r['precision'] is not None else ([], [])
            ax.plot(*pt, MARKER[m], color=COLOR[m], ms=7, mec='white', mew=1.2, label=LABEL[m],
                    zorder=3)
        ax.set_title('h = %d samples' % h, loc='left', fontsize=9)
        ax.set_xlabel('recall (samples)', fontsize=8)
        ax.set_xlim(0, 1.02)
        ax.set_ylim(0, 1.02)
        style(ax)
    axes[0].set_ylabel('precision', fontsize=8)
    axes[-1].legend(fontsize=7, frameon=False, title='marker: operating point', title_fontsize=7)
    fig.suptitle('Test runs: precision and recall per out-of-burst sample '
                 '(dots: stored curve points, sparse at low recall)', x=0.01, ha='left', fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def lines_vs_h(ax, test, rows, key, ls='-', label=True):
    hs = test['horizons']
    for m in present(test):
        ys = [np.nan if rows[m, h][key] is None else rows[m, h][key] for h in hs]
        ax.plot(hs, ys, ls=ls, color=COLOR[m], lw=1.6, marker=MARKER[m], ms=6, mec='white',
                mew=1.0, label=LABEL[m] if label else None)
    ax.set_xscale('log')
    ax.set_xticks(hs)
    ax.set_xticklabels(['%d' % h for h in hs])
    ax.minorticks_off()
    ax.set_ylim(0, 1.02)
    ax.set_xlabel('horizon h (samples)', fontsize=8)
    style(ax)


def legend_below(fig, ax, fontsize=8):
    h, l = ax.get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.legend(h, l, loc='lower center', ncol=len(l), fontsize=fontsize, frameon=False)


def fig_summary(test, path):
    """For the report (one column wide): F1, and the in-time share after lag."""
    rows = rows_of(test, 'all')
    fig, axes = plt.subplots(1, 2, figsize=(6.2, 2.9), sharey=True)
    lines_vs_h(axes[0], test, rows, 'f1')
    axes[0].set_title('event-based F1', loc='left', fontsize=9)
    lines_vs_h(axes[1], test, rows, 'in_time_share_predicted')
    axes[1].set_title('predicted bursts warned in time', loc='left', fontsize=9)
    legend_below(fig, axes[0])
    fig.savefig(path, dpi=200)
    plt.close(fig)


def fig_f1(test, path):
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.3), sharey=True)
    for ax, subset, title in zip(axes, ('all', 'stall_free'),
                                 ('all bursts', 'bursts with no stall before onset')):
        lines_vs_h(ax, test, rows_of(test, subset), 'f1')
        ax.set_title(title, loc='left', fontsize=9)
    axes[0].set_ylabel('event-based F1', fontsize=8)
    fig.suptitle('Test runs: F1 against the horizon', x=0.01, ha='left', fontsize=10)
    legend_below(fig, axes[0])
    fig.savefig(path, dpi=200)
    plt.close(fig)


def fig_intime(test, path):
    rows = rows_of(test, 'all')
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.3), sharey=True)
    lines_vs_h(axes[0], test, rows, 'in_time_share_predicted')
    axes[0].set_title('of predicted bursts', loc='left', fontsize=9)
    lines_vs_h(axes[1], test, rows, 'in_time_share_bursts')
    axes[1].set_title('of all bursts', loc='left', fontsize=9)
    axes[0].set_ylabel('share warned in time', fontsize=8)
    fig.suptitle('Test runs: alarm report in hand before the onset probe is sent', x=0.01,
                 ha='left', fontsize=10)
    legend_below(fig, axes[0])
    fig.savefig(path, dpi=200)
    plt.close(fig)


def fig_lead(test, path):
    hs = test['horizons']
    fig, axes = plt.subplots(1, len(hs), figsize=(10, 3.3), sharey=True)
    for ax, h in zip(axes, hs):
        for m in present(test):
            x = np.sort(test['lead_after_lag_samples'][m][str(h)])
            if len(x):
                ax.step(x, np.arange(1, len(x) + 1) / len(x), where='post', color=COLOR[m],
                        lw=1.6, label=LABEL[m])
        ax.axvline(0, color=INK, lw=1, ls='--')
        ax.set_title('h = %d samples' % h, loc='left', fontsize=9)
        ax.set_xlabel('lead after lag (samples)', fontsize=8)
        ax.set_ylim(0, 1.02)
        style(ax)
    axes[0].set_ylabel('share of predicted bursts', fontsize=8)
    axes[0].legend(fontsize=7, frameon=False)
    fig.suptitle('Test runs: lead left after the telemetry lag, cumulative over predicted bursts '
                 '(right of the dashed line = in time)', x=0.01, ha='left', fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def fig_importance(cv, path, top=12):
    imp = cv['lgbm_importance']
    hs = [str(h) for h in cv['horizons']]
    kinds = [('gain', 'share of total gain')]
    if 'permutation' in imp[hs[0]]:
        kinds.append(('permutation', 'drop in out-of-fold PR-AUC when shuffled'))
    fig, axes = plt.subplots(len(kinds), len(hs), figsize=(10, 2.9 * len(kinds)), squeeze=False)
    for i, (kind, xlabel) in enumerate(kinds):
        for ax, h in zip(axes[i], hs):
            items = sorted(imp[h][kind].items(), key=lambda kv: kv[1], reverse=True)[:top][::-1]
            ax.barh([k for k, _ in items], [v for _, v in items], color=COLOR['threshold'],
                    height=0.62)
            ax.set_title('h = %s, %s' % (h, kind), loc='left', fontsize=9)
            ax.set_xlabel(xlabel, fontsize=8)
            style(ax)
            ax.grid(axis='y', visible=False)
            ax.tick_params(axis='y', labelsize=7, length=0)
    fig.suptitle('LightGBM feature importance, cross-validation on the training runs '
                 '(top %d per panel)' % top, x=0.01, ha='left', fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def write_table(test, cv, path):
    """Test results for all bursts as LaTeX rows, with the cross-validated F1."""
    rows, cvf1 = rows_of(test, 'all'), {(r['model'], r['h']): r['f1'] for r in cv['rows']}
    f = lambda v, p='%.3f': '--' if v is None else p % v
    pct = lambda v: '--' if v is None else '%.0f\\%%' % (100 * v)
    out = ['\\begin{tabular}{@{}rlrrccccrrrr@{}}', '\\toprule',
           '$h$ & Predictor & PR-AUC & Alarms/min & Prec. & Recall & F1 & F1 (CV) & Lead & '
           'Lead after lag & \\multicolumn{2}{c}{In time, of} \\\\',
           ' & & & & & & & & (median) & (median) & predicted & all bursts \\\\']
    for h in test['horizons']:
        out.append('\\midrule')
        for m in present(test):
            r = rows[m, h]
            out.append(' & '.join([
                '%d' % h, LABEL[m], f(r['pr_auc']), '%.0f' % r['alarms_per_min'], f(r['precision']),
                f(r['recall']), f(r['f1']), f(cvf1.get((m, h))), f(r['lead_median_samples'], '%g'),
                f(r['lead_after_lag_median'], '$%.1f$'), pct(r['in_time_share_predicted']),
                pct(r['in_time_share_bursts'])]) + ' \\\\')
    out += ['\\bottomrule', '\\end{tabular}']
    with open(path, 'w') as fh:
        fh.write('\n'.join(out) + '\n')


def lag_prf(row):
    """Precision, recall and F1 when an alarm is a true positive only if its
    report is in hand before the onset probe is sent (required lead L = 0 in
    telemetry_lag.lag_counts)."""
    b = row['by_required_lead']['0']
    p, r = b['precision'], b['recall']
    f1 = None if p is None or r is None else (0.0 if p + r == 0 else 2 * p * r / (p + r))
    return p, r, f1


def write_lag_table(test, path):
    """Lag-adjusted precision, recall and F1 on the test runs, all bursts."""
    rows, hs = rows_of(test, 'all'), test['horizons']
    f = lambda v: '--' if v is None else '%.3f' % v
    out = ['\\begin{tabular}{@{}l' + 'ccc' * len(hs) + '@{}}', '\\toprule',
           ' & ' + ' & '.join('\\multicolumn{3}{c}{$h=%d$}' % h for h in hs) + ' \\\\',
           ' '.join('\\cmidrule(lr){%d-%d}' % (2 + 3 * i, 4 + 3 * i) for i in range(len(hs))),
           'Predictor' + ' & Prec. & Rec. & F1' * len(hs) + ' \\\\', '\\midrule']
    for m in present(test):
        out.append(' & '.join([LABEL[m]] + [f(v) for h in hs for v in lag_prf(rows[m, h])])
                   + ' \\\\')
    out += ['\\bottomrule', '\\end{tabular}']
    with open(path, 'w') as fh:
        fh.write('\n'.join(out) + '\n')


def main():
    with open('data/m3-test.json') as f:
        test = json.load(f)
    with open('data/m3-cv.json') as f:
        cv = json.load(f)
    fig_pr(test, 'data/m3-pr-curves.png')
    fig_summary(test, 'data/m3-summary.png')
    fig_f1(test, 'data/m3-f1-vs-h.png')
    fig_intime(test, 'data/m3-intime-vs-h.png')
    fig_lead(test, 'data/m3-lead-after-lag.png')
    fig_importance(cv, 'data/m3-importance.png')
    write_table(test, cv, 'report/m3_results.tex')
    write_lag_table(test, 'report/m3_lag_results.tex')
    for name in REPORT_FIGURES:
        shutil.copy('data/%s.png' % name, 'report/%s.png' % name)
    print('wrote data/m3-{summary,pr-curves,f1-vs-h,intime-vs-h,lead-after-lag,importance}.png, '
          'report/m3_results.tex, report/m3_lag_results.tex and report/{%s}.png' % ','.join(REPORT_FIGURES))


if __name__ == '__main__':
    main()
