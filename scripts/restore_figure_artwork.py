"""Restore author-supplied artwork inputs; this does not recompute underlying measurements."""
from pathlib import Path
import json,hashlib,shutil
R=Path(__file__).resolve().parents[1];manifest=R/'figure_assets/ASSET_MANIFEST.json'
if not manifest.exists():raise SystemExit('Extract the companion data package, including figure_assets/.')
out=R/'results/author_supplied_artwork';out.mkdir(parents=True,exist_ok=True)
for row in json.loads(manifest.read_text()):
 p=R/row['path'];assert hashlib.sha256(p.read_bytes()).hexdigest()==row['sha256'],row['path'];shutil.copyfile(p,out/p.name)
print('Restored author-supplied figure inputs; manuscript LaTeX overlays and assembly are separate.')
