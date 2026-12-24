"""Numerically verified fast equivalent of the common two-benefit MCDM scorer."""
import numpy as np
from numba import njit

@njit(cache=True)
def midfraction(v):
 ix=np.argsort(-v);q=np.empty(len(v));i=0
 while i<len(v):
  j=i+1
  while j<len(v) and v[ix[j]]==v[ix[i]]:j+=1
  for k in range(i,j):q[ix[k]]=(i+j)/2/len(v)
  i=j
 return q

@njit(cache=True)
def lexscore(x,first,interval):
 n=len(x);p=x[:,first].copy();s=x[:,1-first]
 if interval>0:p=np.floor(p/interval)
 key=p*(2*n+1)+s
 return 1-midfraction(key)

@njit(cache=True)
def depths(x):
 n=len(x);order=np.argsort(-(x[:,0]*(2*n+1)+x[:,1]));levels=np.unique(x[:,1])[::-1]
 coords=np.searchsorted(-levels,-x[:,1])+1
 bit=np.zeros(len(levels)+1,np.int64);dep=np.zeros(n,np.int64);i=0
 while i<n:
  j=i+1
  while j<n and x[order[j],0]==x[order[i],0] and x[order[j],1]==x[order[i],1]:j+=1
  c=coords[order[i]];a=c;v=0
  while a>0:v=max(v,bit[a]);a-=a&-a
  for k in range(i,j):dep[order[k]]=v+1
  a=c
  while a<len(bit):bit[a]=max(bit[a],v+1);a+=a&-a
  i=j
 return dep

@njit(cache=True)
def invariant(x):
 n=len(x);out=np.empty((n,8))
 out[:,0]=lexscore(x,0,0.);out[:,1]=lexscore(x,1,0.)
 out[:,2]=lexscore(x,0,.05);out[:,3]=lexscore(x,1,.05)
 dep=depths(x);out[:,4]=-dep.astype(np.float64);out[:,5]=1-midfraction(-dep.astype(np.float64))
 for level in np.unique(dep):
  ids=np.where(dep==level)[0]
  order=np.argsort(x[ids,0]*(2*n+1)+x[ids,1]);unique=np.empty(len(ids),np.int64);inv=np.empty(len(ids),np.int64);nu=0
  for k in range(len(order)):
   j=order[k]
   if k==0 or x[ids[j],0]!=x[ids[order[k-1]],0] or x[ids[j],1]!=x[ids[order[k-1]],1]:unique[nu]=j;nu+=1
   inv[j]=nu-1
  unique=unique[:nu];crowd=np.zeros(nu)
  if nu<=2:crowd[:]=np.inf
  else:
   for dimension in range(2):
    vals=x[ids[unique],dimension];oi=np.argsort(vals);span=vals.max()-vals.min()
    if span==0:continue
    crowd[oi[0]]=np.inf;crowd[oi[-1]]=np.inf
    for k in range(1,nu-1):crowd[oi[k]]+=(vals[oi[k+1]]-vals[oi[k-1]])/span
  scores=1-midfraction(crowd[inv])
  for k in range(len(ids)):out[ids[k],6]=-level+.25*scores[k]
 out[:,7]=-dep+.25*(1-np.sqrt(((1-x)**2).sum(axis=1))/np.sqrt(2))
 return out

INVARIANT=['Lex B-first','Lex E-first','Lex B-first interval .05','Lex E-first interval .05','Pareto depth','Pareto percentile','Pareto crowding','Pareto ideal']
def div(a,b,fill=0):return np.divide(a,b,out=np.full_like(np.asarray(a,dtype=float),fill),where=np.asarray(b)!=0)
def scores(x,w=.5,base=None):
 x=np.asarray(x,float);ww=np.array([w,1-w]);gap=(1-x)*ww
 result={}
 result['WSM']=x@ww
 active=ww>0
 def gm(r):
  if r==0:return np.prod(np.power(x[:,active],ww[active]),axis=1)
  if r<0:
   a=np.zeros(len(x));good=(x[:,active]>0).all(1);a[good]=np.sum(ww[active]*x[good][:,active]**r,axis=1)**(1/r);return a
  return np.sum(ww*x**r,axis=1)**(1/r)
 result['WPM']=gm(0)
 for fixed,name in [(False,'TOPSIS vector'),(True,'TOPSIS fixed')]:
  y=x*ww if fixed else div(x,np.linalg.norm(x,axis=0))*ww
  ideal=ww if fixed else y.max(0);anti=np.zeros(2) if fixed else y.min(0)
  plus=np.linalg.norm(y-ideal,axis=1);minus=np.linalg.norm(y-anti,axis=1)
  result[name]=div(minus,minus+plus,.5)
 r=div(x.max(0)-x,np.ptp(x,axis=0))*ww
 utility=r.sum(1);maximum=r.max(1)
 result['VIKOR']=-(.5*div(utility-utility.min(),np.ptp(utility))+.5*div(maximum-maximum.min(),np.ptp(maximum)))
 result['Chebyshev']=-gap.max(1);result['Augmented Chebyshev']=-(gap.max(1)+1e-4*gap.sum(1))
 for p in [1,2,3,5,10]:result[f'Compromise L{p}']=-np.sum(gap**p,axis=1)**(1/p)
 result['Compromise Linf']=-gap.max(1);result['Harmonic']=gm(-1)
 for r in [-5,-2,-1,0,1,2,5]:result[f'Generalized mean r={r}']=gm(r)
 result['Generalized minimum']=x[:,active].min(1);result['Generalized maximum']=x[:,active].max(1)
 result['Rank product']=-np.prod(1-x,axis=1);result['Borda']=x.mean(1)
 inv=invariant(x) if base is None else base
 for j,name in enumerate(INVARIANT):result[name]=inv[:,j]
 return result,inv
