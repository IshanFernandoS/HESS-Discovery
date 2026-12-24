"""Shared plotting style for the supplementary figure scripts."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.text import Text

OUT=Path(__file__).resolve().parents[1]/'reproduced_figures'
WIDTH=165/25.4
INK='#292B2C'
SECONDARY='#5C6367'
GUIDE='#899499'
PALETTE={
    'specimens':{'HEC9 Re':'#8651A1','HEC9 Sc':'#E28A25','HEC9 Y':'#35A4BC',
        'HEC10 Re+Sc':'#D65B37','HEC10 Re+Y':'#447FBA','HEC10 Sc+Y':'#23896D'},
    'elements':{'Re':'#8651A1','Sc':'#DF7C24','Y':'#159C9C'},
    'methods':{'Sequential':'#D65B37','EFA-only':'#3F7894'},
    'flow':{'retained':'#F2B36B','selected':'#D96B32','outside':'#E2E6E8','node':'#B9C4C8'},
    'overlap':{'EFA-only':'#AFCBDC','Shared':'#B9B5C4','Sequential-only':'#F1BC87'},
    'background':'#C4CDD1',
    'heatmap':{'depleted':'#467F9D','nominal':'#F7F5EF','enriched':'#E48A35',
               'non_nominal':'#E1E4E5','near_background':'#FFFFFF'},
    'xrd':'#3F7182', 'literature':'#557C91'}
SHAPES={'HEC9 Re':'D','HEC9 Sc':'o','HEC9 Y':'^',
        'HEC10 Re+Sc':'s','HEC10 Re+Y':'v','HEC10 Sc+Y':'P'}
ELEMENT_SHAPES={'Re':'D','Sc':'o','Y':'v'}


def configure():
    plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Arial','DejaVu Sans'],
        'font.size':8.5,'axes.labelsize':8.5,'axes.titlesize':9,'xtick.labelsize':8,
        'ytick.labelsize':8,'mathtext.fontset':'dejavusans','axes.linewidth':.65,
        'axes.edgecolor':INK,'axes.labelcolor':INK,'text.color':INK,'xtick.color':INK,
        'ytick.color':INK,'axes.spines.top':False,'axes.spines.right':False,'axes.grid':False,
        'xtick.major.width':.65,'ytick.major.width':.65,'xtick.major.size':3,'ytick.major.size':3,
        'legend.frameon':False,'legend.fontsize':8,'figure.facecolor':'white','axes.facecolor':'white',
        'savefig.facecolor':'white','svg.fonttype':'none','pdf.fonttype':42,'ps.fonttype':42,
        'path.simplify':False,'text.usetex':False,'svg.hashsalt':'HEC-figures'})


def heatmap():
    p=PALETTE['heatmap']
    return LinearSegmentedColormap.from_list('nominal_reference',
        [p['depleted'],p['nominal'],p['enriched']]),TwoSlopeNorm(vmin=0,vcenter=1,vmax=1.5)


def heading(fig,x,y,letter,title):
    fig.text(x,y,letter,fontweight='bold',fontsize=11,va='bottom')
    fig.text(x+.040,y+.0007,title,fontsize=9.3,va='bottom')


def finish(fig,stem):
    """Save a figure as PDF, SVG and 600-dpi PNG in reproduced_figures/."""
    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT/f'{stem}.pdf',metadata={'CreationDate':None,'ModDate':None})
    fig.savefig(OUT/f'{stem}.svg',metadata={'Date':None})
    fig.savefig(OUT/f'{stem}_600dpi.png',dpi=600)
    plt.close(fig)
    return {'figure':stem}
