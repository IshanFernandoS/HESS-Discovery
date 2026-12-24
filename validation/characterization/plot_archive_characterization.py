"""Plot released SEM pixels, matrix EDS and SPS data without source-document inputs.

These are numerical/source-image panels, not pixel-identical manuscript artwork.
No interpolation, smoothing or image alteration is applied.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'reproduced_figures'
ORDER=['HEC9_Re','HEC9_Sc','HEC10_ReSc','HEC10_ReY','HEC9_Y','HEC10_ScY']


def save(figure,name):
    for ext in ['pdf','svg','png']:
        figure.savefig(OUT/(name+'.'+ext),dpi=600)
    plt.close(figure)


def main():
    OUT.mkdir(exist_ok=True)
    plt.rcParams.update({'pdf.fonttype':42,'svg.fonttype':'none','font.size':8,'axes.linewidth':.7})
    fig,axes=plt.subplots(2,3,figsize=(9,6),layout='constrained')
    for ax,sample in zip(axes.flat,ORDER):
        with Image.open(ROOT/'figure_inputs'/(sample+'_SEM.png')) as im:
            ax.imshow(np.asarray(im),interpolation='none')
        ax.set_title(sample.replace('_',' '));ax.set_axis_off()
    save(fig,'SEM_source_panels')
    eds=pd.read_csv(ROOT/'data/matrix_compositions.csv')
    fig,axes=plt.subplots(2,3,figsize=(9,5),layout='constrained')
    for ax,sample in zip(axes.flat,ORDER):
        frame=eds[eds.sample_id.eq(sample)&eds.nominally_present.astype(bool)]
        x=np.arange(len(frame));colors=plt.get_cmap('viridis')(np.linspace(.1,.85,len(frame)))
        ax.scatter(x,frame.mean_metal_cation_at_percent,c=colors,s=22,zorder=3)
        known=frame.sd_metal_cation_at_percent.notna()
        ax.errorbar(x[known],frame.loc[known,'mean_metal_cation_at_percent'],yerr=frame.loc[known,'sd_metal_cation_at_percent'],fmt='none',ecolor='.4',elinewidth=.8,capsize=2)
        ax.set_xticks(x,frame.element);ax.set_title(sample.replace('_',' '))
        ax.set_ylabel('Matrix cation concentration (at.%)');ax.grid(color='.93',linewidth=.5);ax.set_axisbelow(True)
    save(fig,'matrix_EDS_source_panels')
    curves=pd.read_csv(ROOT/'processing/sps_series.csv')
    groups=list(curves.groupby(['sample_id','quantity','unit'],sort=False))
    fig,axes=plt.subplots(len(groups),1,figsize=(7,max(3,1.8*len(groups))),squeeze=False,layout='constrained')
    for i,((sample,quantity,unit),frame) in enumerate(groups):
        ax=axes[i,0];time=frame.time_s.notna().all()
        x=frame.time_s if time else frame.temperature_C
        ax.plot(x,frame.value,color=plt.get_cmap('viridis')(.15+.65*i/max(1,len(groups)-1)),linewidth=1)
        ax.set(xlabel='Time (s)' if time else 'Temperature (°C)',ylabel=quantity.replace('_',' ')+' ('+str(unit)+')',title=sample.replace('_',' '))
        ax.grid(color='.93',linewidth=.5)
    save(fig,'SPS_source_curves')
    print('Released SEM, EDS and SPS source panels generated; no manuscript PDF or montage required.')


if __name__=='__main__':
    main()
