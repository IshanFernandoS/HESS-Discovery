#!/usr/bin/env python3
"""Assemble Figs. 2, S18, S19 and S27 from the raw XRD scans and the SEM, EDS and SPS panels.

Reads the Data 3 montage, EDS panel and scans. Page two of Fig. S18 also uses
the Sc+Y SPS display embedded in the supplementary materials PDF.
For the XRD traces alone, use plot_xrd.py.
"""
from pathlib import Path
import argparse, csv, hashlib, io, json
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

ap=argparse.ArgumentParser(description=__doc__)
ap.add_argument('--inputs',type=Path,default=Path(__file__).parent/'inputs')
ap.add_argument('--data',type=Path,default=Path(__file__).parent.parent)
ap.add_argument('--output',type=Path,default=Path(__file__).parent/'reproduced'/'outputs')
ap.add_argument('--previews',type=Path,default=Path(__file__).parent/'reproduced'/'previews')
ap.add_argument('--supplementary-pdf', type=Path, help='supplementary materials PDF containing the complete Fig. S18 Sc+Y SPS display')
a=ap.parse_args();a.output.mkdir(parents=True,exist_ok=True);a.previews.mkdir(parents=True,exist_ok=True)
plt.rcParams.update({'font.family':'serif','font.serif':['Liberation Serif','STIXGeneral','DejaVu Serif'],'mathtext.fontset':'stix','pdf.fonttype':42,
 'ps.fonttype':42,'axes.linewidth':.8,'xtick.direction':'in','ytick.direction':'in',
 'savefig.facecolor':'white','figure.facecolor':'white','path.simplify':False})
ORDER=['HEC9_Re','HEC9_Sc','HEC10_ReSc','HEC10_ReY','HEC9_Y','HEC10_ScY']
LABEL=dict(zip(ORDER,['HEC9 Re','HEC9 Sc','HEC10 Re+Sc','HEC10 Re+Y','HEC9 Y','HEC10 Sc+Y']))
FILES=dict(zip(ORDER,['HEC8+Re.xy','HEC8+Sc.xy','HEC8+Sc+Re.xy','HEC8+Y+Re.xy','HEC8+Y.xy','HEC8+Sc+Y.xy']))
COLORS=dict(zip(ORDER,['#46327e','#327d9f','#268e8e','#29af7f','#79b247','#9fac28']))
TRACES={};norm_records=[]
for sid in ORDER:
 x,y=np.loadtxt(a.data/'raw_xrd'/FILES[sid]).T
 m=(x>=34)&(x<=36);n=float(y[m].max())
 TRACES[sid]=(x,y,y/n)
 norm_records.append({'sample':sid,'source_file':FILES[sid],'normalizer_raw_counts':n,
  'normalization_window_min_2theta':34,'normalization_window_max_2theta':36,
  'full_scan_max_normalized':float(y.max()/n)})
manifest={'description':__doc__,'raw_counts_unchanged':True,'raw_angles_unchanged':True,
 'normalization':'Divide every intensity by its raw maximum between 34 and 36 degrees (matrix 111). No background subtraction, smoothing or resampling.',
 'main_figure_2':{'SEM_source':'experimental_grid_original.png',
  'SEM_crops':'[780,86+605*i,1417,635+605*i]; i=0..5 for Re,Y,Sc,ReSc,ScY,ReY',
  'SEM_scale_bars':{'main_length_pixels':104,'main_micrometres':30,
    'inset_length_pixels':83,'inset_micrometres':5,
    'display':'Source-calibrated bar lengths preserved. White bars and labels redrawn on small black annotation backgrounds.'},
  'preserved_EDS_source_pixel_rectangle':[5140,340,8180,8460]},
 'figure_S18':{'layout':'Two pages, three samples per page; capital panel labels.',
  'preserved_SPS_and_SEM_source_pixel_rectangle':[0,0,1417,3686],
  'ScY_SPS_source':'Supplementary materials, Fig. S18, HEC10 Sc+Y SPS panel',
  'ScY_SPS_display':'RGB plot-area pixels from the manuscript figure, with the manuscript axis limits.'},
 'inputs':{},'outputs':{}}
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def rgb(name):
 p=a.inputs/name;manifest['inputs'][name]=sha(p)
 im=Image.open(p).convert('RGBA');out=Image.new('RGBA',im.size,'white');out.alpha_composite(im)
 return out.convert('RGB')
def image_at(fig,im,rect,W,H):
 x0,y0,x1,y1=rect;ax=fig.add_axes([x0/W,1-y1/H,(x1-x0)/W,(y1-y0)/H])
 ax.imshow(im,interpolation='none',aspect='auto');ax.set_axis_off();return ax
SI_ORDER=['HEC9_Re','HEC9_Y','HEC9_Sc','HEC10_ReSc','HEC10_ScY','HEC10_ReY']
grid_im=rgb('experimental_grid_original.png')
def sem_image(sid):
 i=SI_ORDER.index(sid)
 return grid_im.crop((780,86+605*i,1417,635+605*i))
def sem_at(fig,sid,rect,W,H,fontsize=14):
 ax=image_at(fig,sem_image(sid),rect,W,H)
 # Pixel distances follow the original, visible scale bars. The annotation
 # backgrounds replace only the old bar/label areas; no image features are added.
 for x0,x1,y,label,box in [
  (464,568,483,'30 µm',(435,470,155,78)),
  (520,603,235,'5 µm',(500,223,125,76))]:
  ax.add_patch(Rectangle((box[0],box[1]),box[2],box[3],color='black',lw=0))
  ax.plot([x0,x1],[y,y],color='white',lw=1.8,solid_capstyle='butt')
  ax.text((x0+x1)/2,y+34,label,ha='center',va='center',color='white',fontsize=fontsize)
 return ax
def scy_sps_curve(pdf):
    import pymupdf

    expected = '7cc2a74215d3fb3a456ea989f3a3647eadb36cb983faf1abb8e5a6d21e5ef384'
    with pymupdf.open(pdf) as document:
        for page in document:
            for item in page.get_images():
                if item[2:4] != (1361, 975):
                    continue
                raw = document.extract_image(item[0])['image']
                im = Image.open(io.BytesIO(raw)).convert('RGB')
                if hashlib.sha256(im.tobytes()).hexdigest() == expected:
                    manifest['inputs']['Sc+Y SPS display (RGB)'] = expected
                    return im
    raise ValueError('The supplied PDF does not contain the reference Fig. S18 Sc+Y display.')

def save(fig,name):
 p=a.output/(name+'.pdf');fig.savefig(p,metadata={'Title':name,'Creator':None,'Producer':None,'CreationDate':None,'ModDate':None})
 fig.savefig(a.previews/(name+'.png'),dpi=120);plt.close(fig);manifest['outputs'][p.name]=sha(p)
def plot_xrd(ax,sid,fontsize=12,labels=False,inset=True,xlim=(25,120)):
 x,raw,y=TRACES[sid]
 ax.plot(x,y,color=COLORS[sid],lw=.8)
 ax.set_xlim(*xlim);ax.set_ylim(-.025,1.22)
 ax.set_xticks([30,60,90,120]);ax.set_yticks([])
 ax.tick_params(labelsize=fontsize,length=3,top=True,right=True)
 ax.grid(axis='x',color='#e5e9ec',lw=.45)
 for spine in ax.spines.values():spine.set_color('#6e7579')
 if sid=='HEC10_ScY':
  px=26.6
  ax.annotate('',xy=(px,1.205),xytext=(px,1.07),arrowprops={'arrowstyle':'->','color':'#6a287d','lw':1.0})
  if inset:
   ins=ax.inset_axes([.45,.43,.52,.45])
   ins.plot(x,y,color=COLORS[sid],lw=.55);ins.set_xlim(25,120);ins.set_ylim(0,1.95)
   ins.set_xticks([30,60,90,120]);ins.set_yticks([0,1,2])
   ins.tick_params(labelsize=fontsize*.55,length=1.6,pad=1)
   ins.set_title('Full intensity range',fontsize=fontsize*.65,pad=1.5)
 if not labels:ax.tick_params(labelbottom=False)

# Figure 2: source SEM pixels with legible, calibrated scale annotations;
# original EDS pixels and unchanged raw-scan XRD display normalization.
im=rgb('figure2_original.png');W,H=im.size
fig=plt.figure(figsize=(W/720,H/720))
image_at(fig,im.crop((5140,340,8180,8460)),(5140,340,8180,8460),W,H)
row_y=[(475,1675),(1740,2940),(3005,4205),(4265,5470),(5535,6735),(6795,8000)]
for i,(sid,(top,bottom)) in enumerate(zip(ORDER,row_y)):
 sem_at(fig,sid,(1004,top,2399,bottom),W,H)
 ax=fig.add_axes([2820/W,1-bottom/H,2270/W,(bottom-top)/H])
 plot_xrd(ax,sid,fontsize=13.5,labels=i==5,inset=False)
 fig.text(970/W,1-(top+bottom)/2/H,LABEL[sid],ha='right',va='center',fontsize=15)
fig.text(65/W,1-165/H,'A  SEM microstructure',fontsize=19,weight='bold',va='center')
fig.text(2820/W,1-165/H,r'B  X-ray diffraction (Cu K$\alpha$)',fontsize=18,weight='bold',va='center')
fig.text(5650/W,1-165/H,'C  Matrix composition (EDS)',fontsize=17.7,weight='bold',va='center')
fig.text(2580/W,.74,r'Intensity / matrix (111) maximum',rotation=90,ha='center',va='center',fontsize=17)
fig.text(3960/W,1-8360/H,r'$2\theta$ (°)',ha='center',va='center',fontsize=17)
for y0,y1,col in [(385,4235,'#00a550'),(4250,8050,'#e22b2b')]:
 fig.add_artist(Rectangle((8/W,1-y1/H), (W-22)/W,(y1-y0)/H,transform=fig.transFigure,fill=False,
  edgecolor=col,lw=.75,linestyle=(0,(3,3))))
save(fig,'figure2_current')

# S18: three samples per page so all panels can be printed at full text width.
# The original SPS and SEM image areas are preserved, except for the Sc+Y SPS
# display, which uses the complete trace as printed in Fig. S18.
im=grid_im;W=im.width;H=1871
scy_curve=scy_sps_curve(a.supplementary_pdf) if a.supplementary_pdf else None
if scy_curve is None:
 print('Fig. S18 page 2 requires --supplementary-pdf. Generating the other figures.')
for part in range(2 if scy_curve is not None else 1):
 fig=plt.figure(figsize=(7.1,7.1*H/W))
 offset=part*1815
 strip=im.crop((0,offset,1417,offset+H))
 # Clear only the old panel-header/sample-label margins in the source raster.
 # This prevents a sub-pixel seam from the preceding row at the page boundary.
 strip.paste('white',(0,0,1417,75))
 strip.paste('white',(0,0,52,H))
 image_at(fig,strip,(0,0,1417,H),W,H)
 fig.add_artist(Rectangle((0,0),52/W,1,transform=fig.transFigure,facecolor='white',edgecolor='none'))
 fig.add_artist(Rectangle((0,1-75/H),1417/W,75/H,transform=fig.transFigure,facecolor='white',edgecolor='none'))
 for j,sid in enumerate(SI_ORDER[3*part:3*part+3]):
  top=139+j*605;bottom=top+435
  if sid=='HEC10_ScY':
   # Cover the abbreviated SPS panel, leaving the SEM unchanged.
   fig.add_artist(Rectangle((52/W,1-(bottom+98)/H),700/W,(435+166)/H,
      transform=fig.transFigure,facecolor='white',edgecolor='none',zorder=2))
   sp=fig.add_axes([170/W,1-bottom/H,440/W,435/H],zorder=3)
   sp.imshow(scy_curve,extent=(400,2200,-.6,2.4),aspect='auto',interpolation='none')
   sp.set_xlim(400,2200);sp.set_ylim(-.6,2.4)
   sp.set_xticks([400,1000,1600,2200]);sp.set_yticks([-.6,0,.6,1.2,1.8,2.4])
   sp.tick_params(labelsize=8,length=2,pad=2)
   sp.set_xlabel('Temperature (°C)',fontsize=8,labelpad=2)
   sp.set_ylabel('Relative piston position (mm)',fontsize=8,labelpad=2)
   sp.text(.5,.91,'Fixed pressure',ha='center',va='top',transform=sp.transAxes,fontsize=8)
   sr=sp.twinx();sr.set_ylim(-.2,.8);sr.set_yticks([-.2,0,.2,.4,.6,.8])
   sr.tick_params(labelsize=8,length=2,pad=2)
   sr.set_ylabel('Piston speed (mm/min)',fontsize=8,labelpad=3)
  ax=fig.add_axes([1518/W,1-bottom/H,443/W,435/H])
  plot_xrd(ax,sid,fontsize=8,labels=True,inset=False)
  ax.set_xlabel(r'$2\theta$ (°)',fontsize=8,labelpad=2)
  ax.set_ylabel(r'$I/I_{111}$',fontsize=10,labelpad=3)
  fig.text(22/W,1-(top+bottom)/2/H,LABEL[sid],ha='center',va='center',rotation=90,fontsize=9.0)
 for x,label in [(390,'A  SPS'),(1095,'B  SEM'),(1740,'C  XRD')]:
  fig.text(x/W,1-30/H,label,ha='center',va='center',fontsize=11,weight='bold')
 save(fig,'figS_full_experimental_grid_part'+str(part+1))

# S19: patterns plotted from the raw XRD data.
fig,axes=plt.subplots(3,2,figsize=(7.1,7.65),gridspec_kw={'width_ratios':[1.45,1]},layout='constrained')
for i,sid in enumerate(['HEC9_Re','HEC9_Y','HEC9_Sc']):
 x,raw,y=TRACES[sid];ax=axes[i,0]
 ax.plot(x,y,color=COLORS[sid],lw=.75);ax.set_xlim(5,120);ax.set_ylim(0,1.15)
 ax.set_title(LABEL[sid],loc='left',fontsize=10,pad=4)
 ax.set_ylabel(r'$I/I_{111}$',fontsize=9);ax.set_xticks([20,40,60,80,100,120]);ax.tick_params(labelsize=8)
 ax.spines[['top','right']].set_visible(False)
 z=axes[i,1];z.plot(x,raw,color=COLORS[sid],lw=.75);z.set_xlim(18,34.4)
 m=(x>=18)&(x<=34.4);z.set_ylim(0,float(raw[m].max())*1.12)
 z.set_title('Low-angle region',loc='left',fontsize=9,pad=4);z.set_ylabel('Counts',fontsize=9)
 z.set_xticks([20,24,28,32]);z.tick_params(labelsize=8);z.spines[['top','right']].set_visible(False)
 for p in (ax,z):p.set_xlabel(r'$2\theta$ (°)',fontsize=9)
save(fig,'figS_hec9_xrd_current')

# S27: full scans and low-angle windows on their original count scales.
fig,axes=plt.subplots(6,2,figsize=(7.1,10.9),gridspec_kw={'width_ratios':[1.65,1]},layout='constrained')
for i,sid in enumerate(ORDER):
 x,raw,_=TRACES[sid]
 ax=axes[i,0]
 ax.plot(x,raw,color=COLORS[sid],lw=.65)
 ax.set_xlim(5,120);ax.set_ylim(0,float(raw.max())*1.08)
 ax.set_title(LABEL[sid],loc='left',fontsize=9,pad=3)
 ax.set_xticks([20,40,60,80,100,120])
 z=axes[i,1]
 z.plot(x,raw,color=COLORS[sid],lw=.65)
 z.set_xlim(18,31.3)
 window=(x>=18)&(x<=31.3)
 z.set_ylim(0,float(raw[window].max())*1.08)
 z.set_xticks([20,24,28,31])
 z.set_title('Low-angle region',loc='left',fontsize=8,pad=3)
 for panel in (ax,z):
  panel.set_xlabel(r'$2\theta$ (°)',fontsize=8,labelpad=2)
  panel.set_ylabel('Counts',fontsize=8,labelpad=2)
  panel.tick_params(labelsize=7,length=2.5)
  panel.spines[['top','right']].set_visible(False)
save(fig,'figS27_full_and_low_angle_raw_counts')

for sid in ORDER:manifest['inputs']['raw_xrd/'+FILES[sid]]=sha(a.data/'raw_xrd'/FILES[sid])
with (a.previews.parent/'xrd_display_normalization.csv').open('w',newline='') as f:
 writer=csv.DictWriter(f,fieldnames=list(norm_records[0]))
 writer.writeheader();writer.writerows(norm_records)
(a.previews.parent/'figure_update_manifest.json').write_text(json.dumps(manifest,indent=2))
print(json.dumps({'outputs':manifest['outputs'],'normalization':norm_records},indent=2))
