
from pathlib import Path
import hashlib,json
R=Path(__file__).resolve().parents[1]
def main():
 p=R/'PACKAGE_SHA256SUMS.txt'
 checked=0;missing=[]
 for line in p.read_text(encoding='utf8').splitlines():
  digest,name=line.split('  ',1);f=R/name
  if not f.exists():missing.append(name);continue
  assert hashlib.sha256(f.read_bytes()).hexdigest()==digest,name
  checked+=1
 assert not missing,missing
 print(json.dumps({'verified_files':checked,'passed':True}))
if __name__=='__main__':main()
