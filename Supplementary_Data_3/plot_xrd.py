"""Plot the six measured XRD scans from raw_xrd/ (Fig. 2B display normalization and Fig. S27 raw counts).

Each trace is divided by its maximum between 34 and 36 degrees 2-theta (matrix
(111) reflection); angles and counts are otherwise unchanged (no smoothing,
resampling or background subtraction). The normalization factors are checked
against publication_figures/xrd_display_normalization.csv.

Usage: python plot_xrd.py
Output: reproduced_figures/xrd_normalized.{pdf,png}, xrd_raw_counts.{pdf,png}
"""
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'reproduced_figures'
ORDER = ['HEC9_Re', 'HEC9_Sc', 'HEC10_ReSc', 'HEC10_ReY', 'HEC9_Y', 'HEC10_ScY']
LABEL = dict(zip(ORDER, ['HEC9 Re', 'HEC9 Sc', 'HEC10 Re+Sc', 'HEC10 Re+Y', 'HEC9 Y', 'HEC10 Sc+Y']))
FILES = dict(zip(ORDER, ['HEC8+Re.xy', 'HEC8+Sc.xy', 'HEC8+Sc+Re.xy', 'HEC8+Y+Re.xy', 'HEC8+Y.xy', 'HEC8+Sc+Y.xy']))
COLORS = dict(zip(ORDER, ['#46327e', '#327d9f', '#268e8e', '#29af7f', '#79b247', '#9fac28']))


def main():
    OUT.mkdir(exist_ok=True)
    stored = pd.read_csv(ROOT/'publication_figures/xrd_display_normalization.csv').set_index('sample')
    traces = {}
    for sid in ORDER:
        x, y = np.loadtxt(ROOT/'raw_xrd'/FILES[sid]).T
        window = (x >= 34) & (x <= 36)
        n = float(y[window].max())
        assert n == stored.loc[sid, 'normalizer_raw_counts'], sid
        traces[sid] = (x, y, n)

    fig, axes = plt.subplots(6, 1, figsize=(4, 8), sharex=True)
    for ax, sid in zip(axes, ORDER):
        x, y, n = traces[sid]
        ax.plot(x, y / n, color=COLORS[sid], lw=.6)
        ax.set_ylim(0, 1.05)
        ax.set_xlim(25, 120)
        ax.text(.98, .8, LABEL[sid], transform=ax.transAxes, ha='right', fontsize=7)
    axes[2].set_ylabel('Intensity / matrix (111) maximum')
    axes[-1].set_xlabel('2θ (°)')
    fig.tight_layout()
    for ext in ['pdf', 'png']:
        fig.savefig(OUT/f'xrd_normalized.{ext}', dpi=300)
    plt.close(fig)

    fig, axes = plt.subplots(6, 1, figsize=(4, 8), sharex=True)
    for ax, sid in zip(axes, ORDER):
        x, y, _ = traces[sid]
        ax.plot(x, y, color=COLORS[sid], lw=.6)
        ax.text(.98, .8, LABEL[sid], transform=ax.transAxes, ha='right', fontsize=7)
    axes[2].set_ylabel('Counts')
    axes[-1].set_xlabel('2θ (°)')
    fig.tight_layout()
    for ext in ['pdf', 'png']:
        fig.savefig(OUT/f'xrd_raw_counts.{ext}', dpi=300)
    plt.close(fig)
    for sid in ORDER:
        x, y, n = traces[sid]
        print(f'{LABEL[sid]:12s} {FILES[sid]:15s} {len(x)} points, {x.min():.3f}-{x.max():.3f} deg, (111) max {n:.0f} counts')


if __name__ == '__main__':
    main()
