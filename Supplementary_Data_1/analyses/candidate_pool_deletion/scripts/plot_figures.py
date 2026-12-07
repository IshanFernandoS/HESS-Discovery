"""Plot the supplementary figures for the rank and candidate-pool sensitivity results.

Reads the CSV files in analyses/candidate_pool_deletion/outputs/.
Usage: python analyses/candidate_pool_deletion/scripts/plot_figures.py
Output: reproduced_figures/figS_rank_baselines, figS_sample_omission, figS_pool_draws
"""
from pathlib import Path
import json
import sys

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parents[1] / 'outputs'
sys.path.insert(0, str(DATA.parents[1]))
import visual_style as s  # noqa: E402

MODES = ['original_numeric', 'NB_Y_tied_rank']
SHORT = {'original_numeric': 'Original numerical ranks',
         'NB_Y_tied_rank': 'Near-background Y tied'}
COLORS = {'original_numeric': s.INK,
          'NB_Y_tied_rank': '#69777A'}
SPECIMENS = ['HEC9 Re', 'HEC9 Sc', 'HEC9 Y', 'HEC10 Re+Sc',
             'HEC10 Sc+Y', 'HEC10 Re+Y']
TOL = 1e-12
CHECKS = {'figures': {}}


def read(name):
    return pd.read_csv(DATA / name, float_precision='round_trip')


def finish(fig, stem, scientific_checks):
    CHECKS['figures'][stem] = s.finish(fig, stem)


def baseline_plot(frame):
    assert len(frame) == 2 and frame.n.eq(6).all()
    fig = plt.figure(figsize=(s.WIDTH, 3.0))
    fig.text(.025, .94, 'Same six specimens: outcome-rank sensitivity', fontsize=10, weight='bold')
    ax = fig.add_axes([.36, .29, .61, .50])
    ax.set_xlim(.72, 1.02); ax.set_ylim(-.42, 1.42)
    ax.set_xticks([.75, .80, .85, .90, .95, 1.0])
    ax.set_yticks([1, 0], ['Original numerical\nranks', 'Near-background Y\ntied in outcome rank'])
    ax.tick_params(axis='y', length=0, pad=10)
    ax.spines['left'].set_visible(False)
    ax.set_xlabel(r'Spearman $\rho$ (displayed range 0.72–1.02)', labelpad=8)
    checks = []
    for mode, y in zip(MODES, [1, 0]):
        row = frame.loc[frame['mode'].eq(mode)].iloc[0]
        values = [row.rho_EFA_percentile, row.rho_sequential]
        line, = ax.plot(values, [y, y], color=s.GUIDE, lw=.9, zorder=1)
        np.testing.assert_array_equal(line.get_xdata(), values)
        for method, value, dy, shape in [('Sequential', values[1], .21, 'o'),
                                         ('EFA-only', values[0], -.21, 's')]:
            mark = ax.scatter(value, y, s=32, color=s.PALETTE['methods'][method], marker=shape, zorder=3)
            np.testing.assert_array_equal(mark.get_offsets()[0], [value, y])
            ax.text(value, y+dy, f'{value:.3f}', ha='center', va='center', fontsize=8)
        ax.text(.725, y, rf'$\Delta\rho={row.delta_sequential_minus_EFA:+.3f}$', va='center', fontsize=8)
        checks.append(row.to_dict())
    handles = [Line2D([], [], ls='', marker=marker, ms=5, color=s.PALETTE['methods'][method], label=label)
               for method, label, marker in [('Sequential', 'Sequential', 'o'), ('EFA-only', 'EFA percentile', 's')]]
    fig.legend(handles=handles, loc='lower center', bbox_to_anchor=(.5, .03), ncol=2, fontsize=8)
    finish(fig, 'figS_rank_baselines', checks)


def omission_plot(frame):
    assert len(frame) == 12 and frame.n.eq(5).all()
    fig = plt.figure(figsize=(s.WIDTH, 4.7))
    fig.text(.025, .947, 'Leave-one-specimen-out influence', fontsize=10, weight='bold')
    ax = fig.add_axes([.23, .20, .725, .58])
    ax.set_xlim(-.055, .17); ax.set_ylim(-.55, 5.55)
    ax.set_yticks(np.arange(6), SPECIMENS[::-1])
    ax.set_xticks([-.05, 0, .05, .10, .15])
    ax.set_xlabel(r'$\Delta\rho$ (sequential − EFA percentile)', labelpad=8)
    ax.set_ylabel('Omitted specimen', labelpad=10)
    ax.axvline(0, color=s.INK, lw=.7)
    ax.grid(axis='x', color='#E3E6E8', lw=.5, zorder=0)
    checks = []
    for y, name in enumerate(SPECIMENS[::-1]):
        group = frame.loc[frame.omitted_sample.eq(name)].set_index('mode')
        values = [float(group.loc[mode, 'delta_sequential_minus_EFA']) for mode in MODES]
        ax.plot(values, [y+.13, y-.13], color='#C6CBCF', lw=.65, zorder=1)
        for mode, value, offset, marker in zip(MODES, values, [.13, -.13], ['o', 'D']):
            mark = ax.scatter(value, y+offset, s=25, color=COLORS[mode], marker=marker, zorder=3)
            np.testing.assert_array_equal(mark.get_offsets()[0], [value, y+offset])
            ax.text(value+(.0035 if value >= 0 else -.0035), y+offset, f'{value:+.3f}',
                    ha='left' if value >= 0 else 'right', va='center', fontsize=8)
            checks.append({'mode': mode, 'omitted_sample': name, 'delta_from_CSV': value})
    handles = [Line2D([], [], ls='', marker=marker, ms=5, color=COLORS[mode], label=SHORT[mode])
               for mode, marker in zip(MODES, ['o', 'D'])]
    fig.legend(handles=handles, loc='upper left', bbox_to_anchor=(.025, .90), ncol=2, fontsize=8)
    fig.text(.025, .045, 'Five retained specimens per row; scores held fixed.\n'
             'Positive differences favour sequential; thin lines pair rank conventions.',
             fontsize=8, color=s.SECONDARY, linespacing=1.3)
    finish(fig, 'figS_sample_omission', checks)


def pool_plot(frame, summary):
    assert len(frame) == 400 and frame.n.eq(6).all()
    assert not frame.duplicated(['mode', 'draw']).any()
    delta_all = frame.delta_sequential_minus_EFA.to_numpy()
    lo, hi = min(float(delta_all.min()), 0), max(float(delta_all.max()), 0)
    span = hi-lo; xmin, xmax = lo-.08*span, hi+.08*span
    # Fixed 20 display bins.
    bins = np.linspace(xmin, xmax, 21)
    top = 10*np.ceil(max(np.histogram(group.delta_sequential_minus_EFA, bins=bins)[0].max()
                        *100/len(group) for _, group in frame.groupby('mode'))/10)+5
    fig = plt.figure(figsize=(s.WIDTH, 5.6))
    fig.text(.025, .960, 'Paired candidate-pool sensitivity', fontsize=10, weight='bold')
    checks = []
    for rownum, mode in enumerate(MODES):
        part = frame.loc[frame['mode'].eq(mode)].sort_values('draw')
        assert len(part) == 200
        np.testing.assert_array_equal(part.draw, np.arange(200))
        values = part.delta_sequential_minus_EFA.to_numpy()
        categories = np.where(values > TOL, 'sequential', np.where(values < -TOL, 'EFA_percentile', 'tie'))
        np.testing.assert_array_equal(part.higher_descriptive_correlation, categories)
        counts = part.higher_descriptive_correlation.value_counts().to_dict()
        record = summary.loc[summary['mode'].eq(mode)].iloc[0]
        for key, col in [('sequential', 'sequential_higher_draws'), ('tie', 'tied_draws'),
                         ('EFA_percentile', 'EFA_higher_draws')]:
            assert counts.get(key, 0) == record[col]
        y = .575 if rownum == 0 else .145
        left = fig.add_axes([.105, y, .325, .245])
        right = fig.add_axes([.650, y, .320, .245])
        bin_counts, _ = np.histogram(values, bins=bins)
        assert bin_counts.sum() == 200
        left.stairs(100*bin_counts/200, bins, fill=True, color=COLORS[mode], alpha=.8, lw=.5)
        left.set_ylabel('Pool draws (%)', labelpad=5)
        left.set_ylim(0, top); left.set_yticks([0, 20, 40, 60])
        unique, multiplicities = np.unique(values, return_counts=True)
        x = np.r_[xmin, unique, xmax]
        cumulative = np.r_[0, np.cumsum(multiplicities)/200, 1]
        line, = right.step(x, cumulative, where='post', color=COLORS[mode], lw=1.15)
        np.testing.assert_array_equal(line.get_xdata(), x)
        np.testing.assert_array_equal(line.get_ydata(), cumulative)
        right.set_ylabel('Cumulative fraction', labelpad=6)
        right.set_ylim(-.02, 1.03); right.set_yticks([0, .25, .5, .75, 1])
        for ax in [left, right]:
            ax.set_xlim(xmin, xmax)
            ax.set_xticks([-.05, 0, .05, .10, .15, .20])
            ax.axvline(0, color=s.INK, lw=.7)
            ax.set_xlabel(r'Paired $\Delta\rho$'+'\n(sequential − EFA percentile)', labelpad=5, fontsize=8)
        fig.text(.025, y+.294, 'AB'[rownum], fontsize=11, weight='bold')
        fig.text(.105, y+.294, SHORT[mode]+'; 200 draws', fontsize=9, weight='bold')
        fig.text(.105, y+.263,
                 f"Sequential higher: {counts.get('sequential', 0)}; tied: {counts.get('tie', 0)}; EFA higher: {counts.get('EFA_percentile', 0)}",
                 fontsize=8, color=s.SECONDARY)
        checks.append({'mode': mode, 'raw_delta_values_preserved': True, 'n': 200,
                       'counts': counts, 'tie_tolerance': TOL, 'common_bin_edges': bins.tolist(),
                       'histogram_counts': bin_counts.tolist(), 'ECDF_unique': unique.tolist(),
                       'ECDF_multiplicities': multiplicities.tolist(), 'common_histogram_ylim': [0, top]})
    fig.text(.025, .025, 'Zero denotes equal correlation.',
             fontsize=8, color=s.SECONDARY)
    finish(fig, 'figS_pool_draws', checks)



def generate():
    s.configure()
    baseline = read('rank_baselines.csv')
    omissions = read('rank_leave_one_out.csv')
    pool = read('pool_draw_correlations.csv')
    summary = read('pool_sensitivity_summary.csv')
    baseline_plot(baseline)
    omission_plot(omissions)
    pool_plot(pool, summary)
    print(json.dumps({'figures': list(CHECKS['figures'])}, indent=2))
    return CHECKS


if __name__ == '__main__':
    generate()
