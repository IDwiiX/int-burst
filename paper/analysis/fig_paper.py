#!/usr/bin/env python3
# Paper, Phase 2: the forest plot and the sampling-rate figure, from result
# files only.
#   .venv/bin/python paper/analysis/fig_paper.py      # paper/figs/forest.pdf, paper/figs/rate.pdf
# Intervals are the envelope of the two registered 95% intervals (bootstrap
# and t-based). Filled circle: h = 10 (20 ms); open square: h = 25 (50 ms).
# A dagger marks an exploratory row (decided after the data were seen).
#   forest  per-seed paired differences of F1, lower offset bound:
#           PQ - FQ with Milestone 4's frozen LightGBM alarms, send-time
#           anchor and in-hand clock (paper/results/anchor.json, 10 seeds);
#           stages are labelled for readers: E2 (the 2x2 study), E3 (fresh seeds)
#           P1, P2, P5, FA-egress - FA (data/m5-result.json, m5b-result.json,
#           20 seeds each); the fluid model, egress - ingress counter
#           (paper/results/baselines.json). Grey band: the +-0.05 margin.
#   rate    PQ - FQ against the sampling rate (paper/results/step0.json, the
#           gaps of item 9), and the same with every prio report delayed by
#           the FIFO - prio difference in R (the dose test).
import os
import sys

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as K  # noqa: E402
import figstyle as FS  # noqa: E402
import numbers_tex as N  # noqa: E402

DAG = '†'
BAND = '#ececec'
GREY = '#8c8c8c'
MK = {10: dict(marker='o', ms=4.0, mfc=FS.INK, mec=FS.INK), 25: dict(marker='s', ms=3.6, mfc='white', mec=FS.INK, mew=0.9)}


def forest_rows():
    an = K.load_json('paper/results/anchor.json')['contrasts']
    A = K.load_json('data/m5-result.json')['result']['settings']['primary']
    B = K.load_json('data/m5b-result.json')['result']['settings']['primary']
    bl = K.load_json('paper/results/baselines.json')['baselines']
    ft = K.load_json('paper/results/field_time.json')['contrasts']
    rows = [('Transport: PQ − FQ, LightGBM', None),
            ('same alarms, send-time anchor (E2)' + DAG, {h: an['lgbm lo send h=%d' % h] for h in (10, 25)}),
            ('same alarms, in-hand clock (E2)' + DAG, {h: an['lgbm lo hand h=%d' % h] for h in (10, 25)}),
            ('P1: fresh seeds, in hand (A)', {h: A[str(h)]['contrasts']['PQ-FQ'] for h in (10, 25)}),
            ('Read point', None),
            ('P2: FA − FQ (A)', {h: A[str(h)]['contrasts']['FA-FQ'] for h in (10, 25)}),
            ('hop latency − depth (A)' + DAG,
             {h: ft['hop latency - depth, lgbm, A, h=%d' % h]['lo'] for h in (10, 25)}),
            ('P5: FA-egress − FQ (B)', {h: B[str(h)]['contrasts']['FAe-FQ'] for h in (10, 25)}),
            ('FA-egress − FA (B)', {h: B[str(h)]['contrasts']['FAe-FA'] for h in (10, 25)}),
            ('fluid model, egress − ingress (B)' + DAG,
             {h: bl['fluid, egress - ingress counter, h=%d' % h]['paired']['lo'] for h in (10, 25)})]
    return rows


def forest():
    rows = forest_rows()
    fig, ax = plt.subplots(figsize=(FS.COL_W, 2.55))
    ax.axvspan(-0.05, 0.05, color=BAND, zorder=0, lw=0)
    ax.axvline(0, color=FS.INK_2, lw=0.6, zorder=1)
    y, ticks, labels, heads = 0, [], [], []
    for label, by in rows:
        if by is None:
            y -= 0.3 if ticks else 0
            ticks.append(y)
            labels.append(label)
            heads.append(len(labels) - 1)
            y -= 0.85
            continue
        for h, dy in ((10, 0.17), (25, -0.17)):
            iv = by[h]
            lo, hi = N.env(iv)
            ax.plot([lo, hi], [y + dy] * 2, color=FS.INK, lw=0.9, zorder=2)
            ax.plot(iv['mean'], y + dy, ls='none', zorder=3, **MK[h])
        ticks.append(y)
        labels.append(label)
        y -= 1
    ax.set_yticks(ticks)
    ax.set_yticklabels(labels, fontsize=6.6)
    for i in heads:
        ax.get_yticklabels()[i].set_fontweight('bold')
        ax.get_yticklabels()[i].set_color(FS.INK)
    ax.tick_params(axis='y', length=0)
    ax.set_ylim(y + 0.4, 0.6)
    ax.set_xlim(-0.34, 0.74)
    ax.set_xticks([-0.2, 0, 0.2, 0.4, 0.6])
    ax.set_xticklabels(['−0.2', '0', '+0.2', '+0.4', '+0.6'])
    ax.set_xlabel('per-seed difference in F1 (mean, 95% intervals)')
    ax.grid(axis='y', visible=False)
    ax.plot([], [], ls='none', label='20 ms', **MK[10])
    ax.plot([], [], ls='none', label='50 ms', **MK[25])
    ax.legend(loc='center right', bbox_to_anchor=(1.0, 0.5), ncol=1, handletextpad=0.2, borderaxespad=0.3)
    FS.save(fig, os.path.join(K.FIGS, 'forest.pdf'))


def rate():
    r = K.load_json('paper/results/step0.json')['factors']
    fs = ['1', '2', '5', '10']
    x = np.arange(len(fs))
    fig, axes = plt.subplots(1, 2, figsize=(FS.COL_W, 1.85), sharey=True, gridspec_kw={'wspace': 0.08})
    for ax, (pred, title) in zip(axes, (('ewma_slope', 'EWMA+slope'), ('holt', 'Holt'))):
        ax.axhspan(-0.05, 0.05, color=BAND, zorder=0, lw=0)
        ax.axhline(0, color=FS.INK_2, lw=0.6, zorder=1)
        for h, dx in ((10, -0.09), (25, 0.09)):
            for kind, col, off in (('gap', FS.INK, -0.05), ('gap_with_prio_delayed', GREY, 0.05)):
                ivs = [r[f]['dose']['%s h=%d' % (pred, h)][kind] for f in fs]
                xs = x + dx + off
                m = [iv['mean'] for iv in ivs]
                for xi, iv in zip(xs, ivs):
                    lo, hi = N.env(iv)
                    ax.plot([xi, xi], [lo, hi], color=col, lw=0.8, zorder=2)
                style = dict(MK[h], mec=col, mfc=col if h == 10 else 'white')
                ax.plot(xs, m, ls='-', lw=0.6, color=col, zorder=3, **style)
        ax.set_title(title, fontsize=7, pad=2)
        ax.set_xticks(x)
        ax.set_xticklabels(['%d\n%s' % (r[f]['hz'], ('%+.1f' % r[f]['dR_lo']['mean']).replace('-', '−'))
                            for f in fs], fontsize=6.4)
        ax.set_xlabel('probe rate (Hz) / ΔR (ms)', fontsize=6.8, labelpad=2)
        ax.set_xlim(-0.5, len(fs) - 0.5)
        ax.grid(axis='x', visible=False)
    axes[0].set_ylabel('PQ − FQ (F1)')
    axes[0].set_ylim(-0.12, 0.11)
    h1 = axes[1].plot([], [], ls='none', label='gap, 20 ms', **MK[10])
    h2 = axes[1].plot([], [], ls='none', label='gap, 50 ms', **MK[25])
    h3 = axes[1].plot([], [], ls='none', label='prio delayed by ΔR', **dict(MK[10], mec=GREY, mfc=GREY))
    fig.legend(handles=h1 + h2 + h3, loc='lower center', ncol=3, bbox_to_anchor=(0.55, 0.97), handletextpad=0.2,
               columnspacing=0.9)
    FS.save(fig, os.path.join(K.FIGS, 'rate.pdf'))


def main():
    FS.setup()
    forest()
    rate()
    K.log('wrote paper/figs/forest.pdf, paper/figs/rate.pdf')


if __name__ == '__main__':
    main()
