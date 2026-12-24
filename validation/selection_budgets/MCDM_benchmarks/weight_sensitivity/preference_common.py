"""Explicit two-benefit preference scores and exact small-cohort outcome distributions."""
from pathlib import Path
import sys
import numpy as np,pandas as pd
from scipy.stats import rankdata
H=Path(__file__).resolve().parent;ROOT=H.parent;BUDGET=ROOT.parent
sys.path.insert(0,str(BUDGET));from budget_engine import masks,choose
MASTER=BUDGET/'02_experimental_endpoints/master_observations.csv'
POOL=BUDGET/'01_screening_methods/candidate_scores.csv'

def read(p):return pd.read_csv(p,float_precision='round_trip')
def priority(v):return 1-(rankdata(-np.round(v,8),method='average')-.5)/len(v)
def objectives(raw):return np.column_stack([priority(raw[:,j]) for j in range(2)])
def scores(x,w=.5,v=.5):
 x=np.asarray(x,float);weights=np.array([w,1-w]);diff=1-x
 out={}
 out['WSM']=x@weights;out['WPM']=np.exp(np.log(np.maximum(x,np.finfo(float).tiny))@weights)
 out['WPM'][np.any((x==0)&(weights>0),axis=1)]=0.
 pos=np.sqrt(np.sum((diff*weights)**2,axis=1));neg=np.sqrt(np.sum((x*weights)**2,axis=1))
 out['TOPSIS_fixed']=np.divide(neg,pos+neg,out=np.full(len(x),.5),where=(pos+neg)>0)
 norm=np.linalg.norm(x,axis=0);z=x/np.where(norm>0,norm,1)*weights
 a=np.linalg.norm(z-z.max(0),axis=1);b=np.linalg.norm(z-z.min(0),axis=1)
 out['TOPSIS_vector']=np.divide(b,a+b,out=np.full(len(x),.5),where=(a+b)>0)
 span=np.ptp(x,axis=0);loss=np.divide(x.max(0)-x,span,out=np.zeros_like(x),where=span>0)*weights
 S=loss.sum(1);R=loss.max(1)
 sn=(S-S.min())/np.ptp(S) if np.ptp(S)>0 else np.zeros(len(S));rn=(R-R.min())/np.ptp(R) if np.ptp(R)>0 else np.zeros(len(R))
 out['VIKOR']=-(v*sn+(1-v)*rn)
 out['Chebyshev']=-np.max(diff*weights,axis=1)
 # Epsilon is a basin-percentile eligibility threshold, followed by EFA priority.
 # If the eligible tier is too small, EFA ranks the remaining candidates.
 out['Epsilon_B']=(x[:,0]>=w).astype(float)+x[:,1]/2
 return out

def load():
 full=read(POOL);raw=full[['Basin support','Raw EFA']].to_numpy();P=np.empty_like(raw)
 for n,g in full.groupby('n_metals'):P[g.index]=objectives(raw[g.index])
 frame=read(MASTER);frame=frame[frame.supports_joint_endpoint_common_basis].reset_index(drop=True)
 assert len(frame)==9
 ix=pd.Index(full.Composition).get_indexer(frame.Composition);assert (ix>=0).all()
 return full,raw,P,frame,ix

def outcome_table(pred,frame):
 out=[];y=frame[['r_min','N_eff_over_n']].to_numpy()
 for k in range(1,len(frame)+1):
  z=choose(masks(len(frame),k),pred)
  vals=z@y/k;best=np.sort(y,axis=0)[-k:].mean(0)
  for j,end in enumerate(['retention','evenness']):
   means=vals[:,j];regret=best[j]-means
   out.append(dict(k=k,endpoint=end,expected_mean=float(means.mean()),oracle_mean=float(best[j]),expected_regret=float(regret.mean()),probability_zero_regret=float(np.isclose(regret,0,rtol=0,atol=1e-12).mean()),possible_shortlists=len(z)))
 return out

def sequential(a,b,lo_a=.05,hi_a=.5,lo_b=.05,hi_b=.5,profile='uniform',conditional=True):
 ca=np.linspace(lo_a,hi_a,40);cb=np.linspace(lo_b,hi_b,40)
 wa=np.ones(40);wb=np.ones(40)
 if profile=='alpha_increasing':wa=np.linspace(1,2,40)
 if profile=='alpha_decreasing':wa=np.linspace(2,1,40)
 if profile=='eta_increasing':wb=np.linspace(1,2,40)
 if profile=='eta_decreasing':wb=np.linspace(2,1,40)
 wa/=wa.sum();wb/=wb.sum()
 qa=1-priority(a);qb=1-priority(b)
 keep=qa[None,:]<=ca[:,None]
 if conditional:
  sort=np.argsort(-np.round(b,8),kind='stable');vals=np.round(b[sort],8)
  first=np.r_[True,vals[1:]!=vals[:-1]];starts=np.maximum.accumulate(np.where(first,np.arange(len(b)),0))
  last=np.r_[vals[:-1]!=vals[1:],True];ends=np.minimum.accumulate(np.where(last,np.arange(len(b))+1,len(b))[::-1])[::-1]
  cs=np.concatenate([np.zeros((40,1)),np.cumsum(keep[:,sort],axis=1)],axis=1)
  count=keep.sum(1)
  q=np.divide((cs[:,starts]+cs[:,ends])/2,count[:,None],out=np.full((40,len(b)),np.inf),where=count[:,None]>0)
  tail=np.r_[np.cumsum(wb[::-1])[::-1],0.]
  h=tail[np.searchsorted(cb,q,side='left')]
  fsorted=np.sum(wa[:,None]*keep[:,sort]*h,axis=0);f=np.empty(len(b));f[sort]=fsorted
 else:
  h=np.sum((qb[:,None]<=cb[None,:])*wb,axis=1);f=np.sum(wa[:,None]*keep,axis=0)*h
 f0=(wa@ca)*(wb@cb)
 return f,(f-f0)/(1-f0),f0
