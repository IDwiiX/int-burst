#!/usr/bin/env python3
# The two Milestone 4 report figures (called by report_m4.py).
#   m4-ceiling   share of bursts for which some probe sent in the h-window was
#                in hand before the onset, per transport (data/m4-test.json)
#   m4-burst     one burst in the four cells: the backlog at s1 and the signal
#                of each cell at the time its report is in hand. Reads the two
#                CSVs of one test seed; the burst is picked by a fixed rule
#                (pick_burst), not by eye.
#   m4-leads    distribution of the lead after lag over the predicted bursts,
#                per predictor and cell (data/m4-test.json); a registered output
# Colour is the transport in all figures (blue fifo, orange prio); grey is the
# ground truth.
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import cells as C  # noqa: E402
from truth import truth  # noqa: E402

BLUE, ORANGE, GRID, INK, MUTED, TRUTH = '#2a78d6', '#eb6834', '#e1e0d9', '#0b0b0b', '#898781', '#5c5b57'
COLOR = {'fifo': BLUE, 'prio': ORANGE}
NAME = {'fifo': 'FIFO', 'prio': 'priority lane'}
PREFIX = 'data/m4-%s-%03d'
E_CELL = {('fifo', 'queue-side'): 'FQ', ('fifo', 'arrival-side'): 'FA',
          ('prio', 'queue-side'): 'PQ', ('prio', 'arrival-side'): 'PA'}


def style(ax):
    ax.grid(color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.spines[['top', 'right']].set_visible(False)
    ax.tick_params(labelsize=8, colors=INK)


def fig_ceiling(res, path, bound='lo'):
    hs = C.HORIZONS
    fig, ax = plt.subplots(figsize=(3.5, 2.7))
    width = 0.38
    for k, mode in enumerate(('fifo', 'prio')):
        c = [res['ceiling'][mode][str(h)][bound] for h in hs]
        x = np.arange(len(hs)) + (k - 0.5) * width
        ax.bar(x, [100.0 * v['share'] for v in c], width=width, color=COLOR[mode], edgecolor='white',
               linewidth=1.5, label=NAME[mode])
        for xi, v in zip(x, c):
            ax.text(xi, 100.0 * v['share'] + 2.5, '%d\nof %d' % (v['warnable'], v['bursts']), ha='center',
                    va='bottom', fontsize=6.5, color=INK, linespacing=0.95)
    ax.set_xticks(np.arange(len(hs)))
    ax.set_xticklabels(['h = %d\n(%d ms)' % (h, 2 * h) for h in hs])
    ax.set_ylim(0, 118)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylabel('bursts with a probe sent in the\nwindow and in hand before the onset (%)', fontsize=7.5, color=INK)
    style(ax)
    ax.grid(axis='x', visible=False)
    ax.legend(fontsize=8, frameon=False, loc='lower left', bbox_to_anchor=(0.0, 1.0), ncol=2, borderaxespad=0.1,
              handlelength=1.2)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def fig_leads(res, path, bound='lo'):
    """Cumulative distribution of the lead after lag over the bursts each
    predictor predicted. Rows: h; columns: predictor; a line per cell."""
    preds = ('ewma_slope', 'holt', 'lgbm')
    label = {'ewma_slope': 'EWMA+slope', 'holt': 'Holt', 'lgbm': 'LightGBM'}
    cells = (('FQ', 'fifo', '-'), ('FA', 'fifo', '--'), ('PQ', 'prio', '-'), ('PA', 'prio', '--'))
    hs = (10, 25)
    fig, axes = plt.subplots(len(hs), len(preds), figsize=(7.2, 4.3), sharey=True, sharex='row')
    for i, h in enumerate(hs):
        for j, p in enumerate(preds):
            ax = axes[i, j]
            ax.axvline(0, color=INK, lw=0.8, ls=':')
            for cell, mode, ls in cells:
                r = res['pooled'][cell][p].get(str(h))
                if r is None:
                    continue                                    # fifo at h = 10: no predictor
                x = np.sort(np.asarray(r['own'][bound]['lead_after_lag_all_ms'], dtype=float))
                ax.plot(x, np.arange(1, len(x) + 1) / len(x), color=COLOR[mode], lw=1.6, ls=ls,
                        label='%s (%s, %s)' % (cell, 'FIFO' if mode == 'fifo' else 'lane',
                                               'queue-side' if cell[1] == 'Q' else 'arrival-side'))
            ax.set_xlim(-2.0 * h, 2.0 * h)
            ax.set_title('%s, h = %d (%d ms)' % (label[p], h, 2 * h), fontsize=8.5, loc='left', color=INK)
            style(ax)
            if j == 0:
                ax.set_ylabel('share of predicted bursts', fontsize=8, color=INK)
            if i == len(hs) - 1:
                ax.set_xlabel('lead after lag (ms)', fontsize=8, color=INK)
    axes[0, 0].text(1, 0.62, 'in time', fontsize=7, color=MUTED, ha='left', va='bottom')
    handles, labels = axes[-1, 0].get_legend_handles_labels()
    fig.legend(handles, labels, fontsize=8, frameon=False, ncol=4, loc='lower center', bbox_to_anchor=(0.5, 0.0),
               handlelength=2.2, columnspacing=1.4)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(path, dpi=200)
    plt.close(fig)


def pick_burst(fifo, prio):
    """The first burst matched across the seed's two runs whose onset shift is
    the closest to the seed's median shift: (index in fifo, index in prio)."""
    d, pairs = C.onset_shift(fifo, prio)
    return pairs[int(np.argmin(np.abs(d - np.median(d))))]


def fig_burst(seed, path, bound='lo', before_ms=90.0, after_ms=70.0, h=10):
    runs = {m: C.load_run(PREFIX % (m, seed)) for m in ('fifo', 'prio')}
    idx = dict(zip(('fifo', 'prio'), pick_burst(runs['fifo'], runs['prio'])))
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 4.1), sharex=True, sharey=True)
    shows = {}                                                  # per cell: when the first report showing Q is in hand
    for row, mode in enumerate(('fifo', 'prio')):
        r = runs[mode]
        onset = r['onsets_ms'][bound][idx[mode]]
        # Ground truth on the collector's clock, with the same offset bound as the onset.
        tr = truth(C.s1_rows(PREFIX % (mode, seed) + '.csv'), mode)
        t_true = (1000.0 * tr['grid_us'].astype(float) + r['offset_ns'][bound] - r['t0_ns']) / 1e6 - onset
        hand = r['send_s'] + r['lag_s'] - onset                 # when each probe's report is in hand
        sent = r['send_s'] - onset
        for col, (side, key, what) in enumerate((('queue-side', 'W', 'reported backlog'),
                                                 ('arrival-side', 'V', 'virtual backlog'))):
            ax = axes[row, col]
            keep = r['recv_s'] & (sent > -before_ms - 60) & (hand < after_ms + 60)
            w = (t_true > -before_ms - 10) & (t_true < after_ms + 10)
            ax.axvspan(-2.0 * h, 0, color=GRID, alpha=0.6, lw=0)
            ax.axhline(C.Q, color=MUTED, lw=0.8, ls='--')
            ax.axvline(0, color=INK, lw=0.8)
            ax.plot(t_true[w], tr['W'][w], color=TRUTH, lw=1.4, drawstyle='steps-post',
                    label='ground truth: backlog at s1')
            ax.plot(hand[keep], r['sig'][key][keep], color=COLOR[mode], lw=1.6, marker='o', ms=2.5,
                    label='%s: the cell\'s signal, when in hand' % NAME[mode])
            # The first report that shows Q, among the probes sent in the window drawn.
            first = np.flatnonzero(keep & (sent > -before_ms) & (r['sig'][key] >= C.Q))
            if len(first):
                t = hand[first[0]]
                shows[E_CELL[mode, side]] = round(float(t), 2)
                ax.plot([t], [r['sig'][key][first[0]]], marker='o', ms=7, mfc='white', mec=COLOR[mode], mew=1.6)
                ax.annotate('shows %d\nat %+.1f ms' % (C.Q, t), (t, r['sig'][key][first[0]]),
                            xytext=(t + 6, 7), fontsize=7.5, color=INK, ha='left', va='bottom',
                            arrowprops=dict(arrowstyle='-', color=MUTED, lw=0.7))
            ax.set_title('%s%s: %s, %s (%s)' % (mode[0].upper(), side[0].upper(), NAME[mode], side, what),
                         fontsize=8.5, loc='left', color=INK)
            ax.set_xlim(-before_ms, after_ms)
            ax.set_ylim(0, 50)
            style(ax)
            if col == 0:
                ax.set_ylabel('packets', fontsize=8, color=INK)
            if row == 1:
                ax.set_xlabel('time from the onset (ms)', fontsize=8, color=INK)
    axes[0, 0].text(-2.0 * h + 1, 48.5, 'h = %d\nwindow' % h, fontsize=7, color=MUTED, va='top', ha='left')
    axes[0, 0].text(-before_ms + 2, C.Q + 1, 'Q = %d' % C.Q, fontsize=7, color=MUTED, va='bottom', ha='left')
    handles = [axes[0, 0].get_lines()[2], axes[0, 0].get_lines()[3], axes[1, 0].get_lines()[3]]
    fig.legend(handles, [hd.get_label() for hd in handles], fontsize=8, frameon=False, ncol=3,
               loc='lower center', bbox_to_anchor=(0.5, 0.0), handlelength=1.6, columnspacing=1.4)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return {'seed': seed, 'burst_index': {m: int(i) for m, i in idx.items()}, 'bound': bound,
            'onset_ms': {m: float(runs[m]['onsets_ms'][bound][idx[m]]) for m in runs},
            'first_report_showing_Q_in_hand_ms_from_onset': shows}
