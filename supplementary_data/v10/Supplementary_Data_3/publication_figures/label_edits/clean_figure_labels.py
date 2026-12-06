#!/usr/bin/env python3
"""Remove unused figure content and standardize display labels, without recalculation."""
from pathlib import Path
import argparse
import json
import hashlib
import fitz

ap=argparse.ArgumentParser(description=__doc__)
ap.add_argument('--project',type=Path,required=True)
ap.add_argument('--output',type=Path,required=True)
a=ap.parse_args();a.output.mkdir(parents=True,exist_ok=True)
FONT_SANS=Path(__file__).parent/'fonts'/'LiberationSans-Regular.ttf'
FONT_SERIF=Path(__file__).parent/'fonts'/'LiberationSerif-Regular.ttf'
assert FONT_SANS.is_file() and FONT_SERIF.is_file(), 'The bundled font files are required.'
manifest={'changes':[]}
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

src=a.project/'figures'/'figS_selection_sa20261014.pdf'
# These rectangles reproduce the exact two viewport restrictions used in
# figures_tex/selection_index_panels.tex, converted from bottom to top origin.
for name,r in [('figS_selection_counts_clean',fitz.Rect(0,25,230,185)),
               ('figS_selection_sensitivity_clean',fitz.Rect(0,232,468,408))]:
 d=fitz.open(src);p=d[0];whole=p.rect
 outside=[fitz.Rect(0,0,whole.width,r.y0),fitz.Rect(0,r.y1,whole.width,whole.height)]
 if r.x0>0:outside.append(fitz.Rect(0,r.y0,r.x0,r.y1))
 if r.x1<whole.width:outside.append(fitz.Rect(r.x1,r.y0,whole.width,r.y1))
 for q in outside:
  if not q.is_empty:p.add_redact_annot(q,fill=False)
 # Remove all text and graphics contained in excluded panels, rather than
 # merely hiding them through the PDF viewport.
 p.apply_redactions(images=2,graphics=1,text=0)
 if name.endswith('sensitivity_clean'):
  # The original label and separate italic I are replaced in the same space.
  p.add_redact_annot(fitz.Rect(217,389,344,405),fill=False)
  p.apply_redactions(images=0,graphics=0,text=0)
  p.insert_text((229,399.6744),'Joint-selection index, I',fontname='LabelSans',fontfile=str(FONT_SANS),fontsize=9,color=(.133,.133,.133))
 nd=fitz.open();np=nd.new_page(width=r.width,height=r.height)
 np.show_pdf_page(np.rect,d,0,clip=r)
 out=a.output/(name+'.pdf');nd.save(out,garbage=4,deflate=True,clean=True)
 # A textual check makes sure the unused older candidate-percentile panel
 # does not survive inside the clean PDF's content stream.
 check=fitz.open(out)[0].get_text()
 assert 'Candidate priority percentiles' not in check
 assert 'Within-order percentile' not in check
 manifest['changes'].append({'input':str(src.name),'input_sha256':sha(src),
  'output':out.name,'sha256':sha(out),'source_clip_points':list(r),
  'operation':'Remove content outside the existing manuscript viewport; preserve visible scientific graphics.'})

# Fig. 3 is a composite raster PDF. Change only the printed literature label;
# the plotted data, axes, scores and marker pixels are left untouched.
src=a.project/'figures'/'figure3_current.pdf';d=fitz.open(src);p=d[0]
p.add_redact_annot(fitz.Rect(0,588.5,92,608.3),fill=(1,1,1))
p.apply_redactions(images=2,graphics=0,text=0)
label='Wang20 no Cr';size=11.0
x=90.0-fitz.get_text_length(label,fontname='tiro',fontsize=size)
p.insert_text((x,602.1),label,fontname='LabelSerif',fontfile=str(FONT_SERIF),fontsize=size,color=(0,0,0))
out=a.output/'figure3_current.pdf';d.save(out,garbage=4,deflate=True,clean=True)
manifest['changes'].append({'input':str(src.name),'input_sha256':sha(src),
 'output':out.name,'sha256':sha(out),'label_rectangle_points':[0,588.5,92,608.3],
 'operation':'Replace display label Wang20 Cr-free with Wang20 no Cr; no plotted values changed.'})

# Use the same name for the same index in the two remaining vector assets.
for filename,labels in [
 ('figS_retention_spreads20261017.pdf',[(92,214,188,227,223.52075),(328,214,424,227,223.52075)]),
 ('figS_evenness_sa20261014.pdf',[(194,253,306,267,262.84073)])]:
 src=a.project/'figures'/filename;d=fitz.open(src);p=d[0]
 for x0,y0,x1,y1,baseline in labels:
  p.add_redact_annot(fitz.Rect(x0,y0,x1,y1),fill=False)
 p.apply_redactions(images=0,graphics=0,text=0)
 for x0,y0,x1,y1,baseline in labels:
  label='Joint-selection index, I';size=8.5
  width=fitz.get_text_length(label,fontname='helv',fontsize=size)
  p.insert_text(((x0+x1-width)/2,baseline),label,fontname='LabelSans',fontfile=str(FONT_SANS),fontsize=size,color=(.133,.133,.133))
 out=a.output/filename;d.save(out,garbage=4,deflate=True,clean=True)
 manifest['changes'].append({'input':src.name,'input_sha256':sha(src),
  'output':out.name,'sha256':sha(out),
  'operation':'Standardize the axis title to Joint-selection index, I; preserve all numerical and graphical content.'})
(a.output/'figure_label_manifest.json').write_text(json.dumps(manifest,indent=2))
print(json.dumps(manifest,indent=2))
