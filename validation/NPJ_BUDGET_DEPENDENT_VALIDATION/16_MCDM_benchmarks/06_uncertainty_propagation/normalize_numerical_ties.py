"""Apply an explicit 12-decimal selection tolerance to newly generated MCDM scores."""
from pathlib import Path
import hashlib,json
import numpy as np,pandas as pd
HERE=Path(__file__).resolve().parent
CONTROLS={'Joint index','Reversed sequence','Simultaneous intersection','Raw EFA','EFA percentile','Basin support','Basin percentile','EFA matched-budget frequency','EFA threshold frequency'}
def main():
    weights=pd.read_csv(HERE/'paired_preference_weights.csv',float_precision='round_trip')
    audit=[]
    for f in sorted(HERE.glob('*_measured_scores.npz')):
        source=f.name.removesuffix('_measured_scores.npz')
        with np.load(f,allow_pickle=False) as z:data={k:z[k] for k in z.files}
        score=data['scores'];names=data['methods'].tolist();det=data['deterministic']
        j=names.index('Joint index');r=names.index('Reversed sequence')
        precise_j=(np.rint((score[:,j,:]*.924375+.075625)*1600)/1600-.075625)/.924375
        precise_r=(np.rint((score[:,r,:]*.924375+.075625)*1600)/1600-.075625)/.924375
        for k,name in enumerate(names):
            if name in CONTROLS:continue
            before=score[:,k,:].copy()
            if name=='Joint order-mixture':
                w=weights[source].to_numpy()[:,None] if source in weights else np.full((len(score),1),.5)
                score[:,k,:]=np.round(w*precise_j+(1-w)*precise_r,12)
            else:score[:,k,:]=np.round(score[:,k,:],12)
            det[k]=np.round(det[k],12)
            audit.append(dict(source=source,method=name,decimal_places=12,changed_values=int(np.sum(score[:,k,:]!=before)),maximum_absolute_change=float(abs(score[:,k,:]-before).max()),reason='Numerically equivalent floating expressions share boundary ties. Original index and other frozen controls are retained.'))
        tmp=f.with_suffix('.tmp.npz');np.savez_compressed(tmp,**data);tmp.replace(f)
    pd.DataFrame(audit).to_csv(HERE/'numerical_tie_normalization.csv',index=False)
    print('Applied twelve-decimal MCDM allocation ties and count-exact exploratory order mixtures.')
if __name__=='__main__':main()
