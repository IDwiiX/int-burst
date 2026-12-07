#!/usr/bin/env python3
# Paper, Phase 1: one look for every figure. Vector PDF, embedded TrueType
# fonts, hairline axes and grid, thin lines. Colour follows the cell in every
# figure (categorical slots 1-4 of the reference palette, in fixed order);
# the second variable (anchor, campaign) is the line style, and lines are
# labelled directly, so identity never rests on colour alone.
import os

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

CELL_COLOR = {'FQ': '#257de0', 'PQ': '#f47230', 'FA': '#00b894', 'FA-egress': '#f2a600'}
INK = '#191919'
INK_2 = '#666666'
GRID = '#e6e6e6'
COL_W = 3.33         # in, one column of ACM sigconf (241 pt)
LINE = 1.3           # pt


def setup():
    plt.rcParams.update({
        'pdf.fonttype': 42, 'ps.fonttype': 42, 'font.family': 'sans-serif', 'font.size': 7.5,
        'axes.labelsize': 7.5, 'axes.titlesize': 7.5, 'xtick.labelsize': 7, 'ytick.labelsize': 7,
        'legend.fontsize': 6.5, 'axes.edgecolor': INK_2, 'axes.linewidth': 0.5, 'axes.labelcolor': INK,
        'xtick.color': INK_2, 'ytick.color': INK_2, 'xtick.major.width': 0.5, 'ytick.major.width': 0.5,
        'xtick.major.size': 2.5, 'ytick.major.size': 2.5, 'axes.grid': True, 'grid.color': GRID,
        'grid.linewidth': 0.5, 'grid.linestyle': '-', 'axes.spines.top': False, 'axes.spines.right': False,
        'lines.linewidth': LINE, 'legend.frameon': False, 'figure.dpi': 150, 'savefig.bbox': 'tight',
        'savefig.pad_inches': 0.02})


def save(fig, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
