"""Plot the selection-budget figure (Section S26) from outputs/pooled_budget_summary.csv.

Usage: python analyses/selection_budget/scripts/plot_selection_budgets.py
Output: reproduced_figures/figS_selection_budget.{pdf,svg,png}
"""
from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ANALYSIS = Path(__file__).resolve().parents[1]
PROJECT = ANALYSIS.parent
sys.path.insert(0,str(PROJECT))
import visual_style as s

STEM = 'figS_selection_budget'


def generate():
    s.configure()
    path = ANALYSIS/'outputs/pooled_budget_summary.csv'
    data = pd.read_csv(path,float_precision='round_trip')
    assert data.k.tolist()==[1,2,3,4,5,6]

    fig = plt.figure(figsize=(s.WIDTH,3.7))
    fig.text(.025,.94,'Selection-budget sensitivity within the six specimens',fontsize=10,weight='bold')
    ax = fig.add_axes([.11,.245,.85,.555])
    ax.set_xlim(.65,6.35); ax.set_ylim(0,1)
    ax.set_xticks(range(1,7)); ax.set_yticks([0,.25,.50,.75,1])
    ax.set_ylabel('Mean minimum matrix abundance,\nrelative to nominal',labelpad=7)
    ax.set_xlabel(r'Selected specimens, $k$ (from the same six)',labelpad=7)
    ax.axvspan(3.5,6.35,color='#E1E5E6',alpha=.45,zorder=0)
    ax.text(4.925,.94,'Includes NB* outcomes',ha='center',va='center',fontsize=8,color=s.SECONDARY)
    records = []
    for method,label,marker,face,size in [('EFA_percentile','EFA percentile','s','white',5.5),
                                         ('sequential','Sequential','o',s.PALETTE['methods']['Sequential'],3.5)]:
        color = s.PALETTE['methods']['Sequential' if method=='sequential' else 'EFA-only']
        y = data['mean_r_min_'+method].to_numpy()
        line, = ax.plot(data.k,y,color=color,lw=1,marker=marker,markersize=size,
                        markerfacecolor=face,markeredgecolor=color,markeredgewidth=.9,label=label,zorder=3)
        np.testing.assert_array_equal(line.get_xdata(),data.k.to_numpy())
        np.testing.assert_array_equal(line.get_ydata(),y)
        records.append({'method':method,'values':y.tolist()})
    ax.text(2,.6305,'0.5805',ha='center',fontsize=8,color=s.PALETTE['methods']['Sequential'])
    ax.text(2,.3455,'0.4105',ha='center',fontsize=8,color=s.PALETTE['methods']['EFA-only'])
    ax.text(4.9,.675,'k = 5: Δ = −0.001\nNB* / boundary-tie sensitive',fontsize=8,
            ha='center',va='center',color=s.SECONDARY,linespacing=1.25)
    ax.plot([5,5],[.58,.315],color=s.GUIDE,lw=.65,ls=(0,(2,2)),zorder=1)
    handles,labels=ax.get_legend_handles_labels()
    fig.legend(handles[::-1],labels[::-1],loc='upper left',bbox_to_anchor=(.11,.90),ncol=2,
               fontsize=8,borderaxespad=0)
    fig.text(.025,.055,'NB*: Y at or near EDS background; reported values used.',fontsize=8,color=s.SECONDARY)
    render=s.finish(fig,STEM)
    print(json.dumps({'figure':STEM,'values':records},indent=2))
    return records


if __name__=='__main__':
    generate()
