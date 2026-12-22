"""Verify the companion numerical validation inputs after extraction."""
from pathlib import Path
import hashlib,json
R=Path(__file__).resolve().parents[1]
p=R/'validation/DATA_MANIFEST.json'
if not p.exists():raise SystemExit('Missing companion validation data: extract the release companion at the repository root.')
rows=json.loads(p.read_text())
for row in rows:
 file=R/row['path']
 if not file.is_file() or hashlib.sha256(file.read_bytes()).hexdigest()!=row['sha256']:raise SystemExit('Checksum mismatch: '+row['path'])
print('Verified',len(rows),'validation inputs.')
