"""Lightweight frozen-release checks; no model fitting or new simulations."""
from pathlib import Path
import argparse,subprocess,sys,json,time
ROOT=Path(__file__).resolve().parents[1]
def main():
 p=argparse.ArgumentParser();p.add_argument('--inference',action='store_true');a=p.parse_args()
 commands=['verify_archive.py','Supplementary_Data_1/verify_data.py','Supplementary_Data_1/screening/verify_joint_selection.py']
 if a.inference:commands.append('Supplementary_Data_1/verify_models.py')
 logs=[]
 out=ROOT/'results/release_verification';out.mkdir(parents=True,exist_ok=True)
 for command in commands:
  t=time.perf_counter();run=subprocess.run([sys.executable,str(ROOT/command)],cwd=ROOT,text=True,encoding='utf8',errors='replace',stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
  logs.append(dict(command=command,returncode=run.returncode,seconds=time.perf_counter()-t,output=run.stdout))
  (out/'execution.json').write_text(json.dumps(logs,indent=2),encoding='utf8')
  print(command,run.returncode,flush=True)
  if run.returncode:print(run.stdout);raise SystemExit(run.returncode)
if __name__=='__main__':main()
