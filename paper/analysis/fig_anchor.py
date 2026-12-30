#!/usr/bin/env python3
# Paper, Phase 1, item 2: the anchor figure, from paper/results/anchor.json only.
#   .venv/bin/python paper/analysis/fig_anchor.py      # paper/figs/anchor.pdf
# Top: the in-time share of the predicted bursts under the send-time anchor
# (FQ, PQ); on the in-hand clock it is 1 by construction. The vertical line is
# h* = (a + W + d) / period from the age model (W = Q/mu). Bottom:
# lag-adjusted F1 of the same alarms under both anchors. EWMA+slope at
# Milestone 4's frozen h = 25 threshold, the same alarms at every h; 10 test
# seeds, lower offset bound. LightGBM and Holt are in the JSON.
import os
import sys

import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as K  # noqa: E402
import figstyle as FS  # noqa: E402

PRED = 'ewma_slope'
BOUND = 'lo'
STYLE = {'send': dict(ls=(0, (3.5, 1.8))), 'hand': dict(ls='-')}
ANCHOR_LABEL = {'send': 'send', 'hand': 'in hand'}


def series(r, cell, anchor, key):
    pts = r['cells'][cell][PRED][BOUND][anchor]
    return [K.PERIOD_MS * p['h'] for p in pts], [p[key] for p in pts]


def main():
    r = K.load_json('paper/results/anchor.json')
    FS.setup()
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(FS.COL_W, 2.7), sharex=True,
                                   gridspec_kw={'height_ratios': [1, 1.25], 'hspace': 0.12})
    hstar = K.PERIOD_MS * r['h_star']['fifo']['W = Q/mu']
    for ax in (ax1, ax2):
        ax.axvline(hstar, color='#999999', lw=0.6, zorder=1)
    # Top: in-time share under the send-time anchor.
    ax1.axhline(1.0, color=FS.INK_2, lw=0.8, ls=(0, (1, 1.5)), zorder=2)
    ax1.text(79, 1.04, 'in hand: 1 by construction', ha='right', va='bottom', color=FS.INK_2, fontsize=6.5)
    for cell in ('FQ', 'PQ'):
        x, y = series(r, cell, 'send', 'in_time_share')
        y = [0.0 if v is None else v for v in y]
        ax1.plot(x, y, color=FS.CELL_COLOR[cell], **STYLE['send'], zorder=3)
    ax1.text(8, 0.80, 'PQ', color=FS.INK, fontsize=7, ha='left')
    ax1.text(10, 0.10, 'FQ', color=FS.INK, fontsize=7, ha='left')
    ax1.text(hstar + 1.2, 0.42, 'model: $a + W + d = h\\Delta$', color=FS.INK_2, fontsize=6.5, ha='left')
    ax1.set_ylim(-0.03, 1.18)
    ax1.set_yticks([0, 0.5, 1])
    ax1.set_ylabel('in-time share,\nsend-time anchor')
    # Bottom: F1 of the same alarms under both anchors.
    for cell in ('FQ', 'PQ'):
        for anchor in ('hand', 'send'):
            x, y = series(r, cell, anchor, 'f1')
            ax2.plot(x, y, color=FS.CELL_COLOR[cell], **STYLE[anchor], zorder=3,
                     label='%s %s' % (cell, ANCHOR_LABEL[anchor]))
    ax2.set_ylim(-0.02, 1.0)
    ax2.set_yticks([0, 0.25, 0.5, 0.75, 1])
    ax2.set_ylabel('lag-adjusted F1')
    ax2.set_xlabel('horizon $h\\Delta$ (ms)')
    ax2.set_xlim(0, 80)
    ax2.set_xticks([0, 20, 40, 50, 60, 80])
    ax2.legend(loc='lower right', ncol=2, handlelength=2.0, columnspacing=0.6, handletextpad=0.3,
               bbox_to_anchor=(1.0, 0.0), fontsize=6.0)
    FS.save(fig, os.path.join(K.FIGS, 'anchor.pdf'))
    K.log('wrote paper/figs/anchor.pdf')


if __name__ == '__main__':
    main()
