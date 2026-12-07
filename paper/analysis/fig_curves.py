#!/usr/bin/env python3
# Paper, Phase 1, item 8: precision-recall curves and lead-time CDFs on
# Milestone 5, from paper/results/curves.json only.
#   .venv/bin/python paper/analysis/fig_curves.py      # paper/figs/pr.pdf, paper/figs/lead_cdf.pdf
# Frozen LightGBM, in-hand scorer, lower bound, pooled over the 20 kept seeds
# of each campaign. FQ, PQ, FA from Campaign A (solid); FA-egress and its
# paired FQ from Campaign B (FQ dashed). Markers: the frozen thresholds. PR
# curves leave out swept thresholds with fewer than 20 alarms in total.
import os
import sys

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as K  # noqa: E402
import figstyle as FS  # noqa: E402

LINES = [('A', 'FQ', 'FQ (A)', '-'), ('A', 'PQ', 'PQ (A)', '-'), ('A', 'FA', 'FA (A)', '-'),
         ('B', 'FAe', 'FA-egress (B)', '-'), ('B', 'FQ', 'FQ (B)', (0, (3.5, 1.8)))]
COLOR = {'FQ': FS.CELL_COLOR['FQ'], 'PQ': FS.CELL_COLOR['PQ'], 'FA': FS.CELL_COLOR['FA'],
         'FAe': FS.CELL_COLOR['FA-egress']}


def panels(title_ms):
    fig, axes = plt.subplots(1, 2, figsize=(FS.COL_W, 1.95), sharey=True, gridspec_kw={'wspace': 0.12})
    for ax, h in zip(axes, K.HORIZONS):
        ax.set_title('h = %d (%d ms)' % (h, K.PERIOD_MS * h), color=FS.INK, pad=3)
    return fig, axes


def legend(fig, axes):
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=5, bbox_to_anchor=(0.5, 0.98), handlelength=2.2,
               columnspacing=0.9, handletextpad=0.4)


def pr(r):
    fig, axes = panels(True)
    for ax, h in zip(axes, K.HORIZONS):
        for camp, cell, label, ls in LINES:
            c = r['curves']['%s %s h=%d' % (camp, cell, h)]
            pts = [p for p in c['points'] if p['precision'] is not None and p['alarms'] >= 20]
            ax.plot([p['recall'] for p in pts], [p['precision'] for p in pts], color=COLOR[cell], ls=ls,
                    lw=FS.LINE if ls == '-' else 1.0, label=label, zorder=3)
            f = c['frozen']
            ax.plot(f['recall'], f['precision'], 'o', ms=3.6, color=COLOR[cell], mec='white', mew=0.7, zorder=4)
        ax.set_xlim(0, 1.0)
        ax.set_ylim(0, 1.0)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1])
        ax.set_xticklabels(['0', '', '0.5', '', '1'])
        ax.set_xlabel('recall')
    axes[0].set_ylabel('precision')
    legend(fig, axes)
    FS.save(fig, os.path.join(K.FIGS, 'pr.pdf'))


def lead_cdf(r):
    fig, axes = panels(True)
    for ax, h in zip(axes, K.HORIZONS):
        for camp, cell, label, ls in LINES:
            x = np.array(r['curves']['%s %s h=%d' % (camp, cell, h)]['leads_ms'])
            y = np.arange(1, len(x) + 1) / len(x)
            ax.step(np.concatenate(([0], x)), np.concatenate(([0], y)), where='post', color=COLOR[cell], ls=ls,
                    lw=FS.LINE if ls == '-' else 1.0, label=label, zorder=3)
        ax.set_xlim(0, K.PERIOD_MS * h)
        ax.set_ylim(0, 1.0)
        ax.set_xlabel('lead (ms)')
    axes[0].set_ylabel('share of warned bursts')
    legend(fig, axes)
    FS.save(fig, os.path.join(K.FIGS, 'lead_cdf.pdf'))


def main():
    r = K.load_json('paper/results/curves.json')
    FS.setup()
    pr(r)
    lead_cdf(r)
    K.log('wrote paper/figs/pr.pdf, paper/figs/lead_cdf.pdf')


if __name__ == '__main__':
    main()
