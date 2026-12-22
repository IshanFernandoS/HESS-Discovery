"""Reconstruct nine screening methods from full-pool dropout EFA sweeps."""
import numpy as np
from numba import njit
from .fixed_screen import all_counts,rankfrac,CUTS

@njit(cache=True)
def calc_draws(b,draws):
 n=draws.shape[1];k=draws.shape[0]
 out=np.empty((k,n,9),np.float32)
 qb=rankfrac(b);fb=np.zeros(n)
 for i in range(n):
  for c in CUTS:
   if qb[i]<=c:fb[i]+=1/40
 for d in range(k):
  e=np.round(draws[d],8);qe=rankfrac(e)
  seq=all_counts(b,e);rev=all_counts(e,b);own=np.zeros(n);matched=np.zeros(n)
  budget_hist=np.zeros(n+1)
  for alpha in CUTS:
   kept=np.where(qb<=alpha)[0]
   if len(kept)==0:continue
   local=rankfrac(e[kept])
   for eta in CUTS:budget_hist[np.sum(local<=eta)]+=1
  pc=np.cumsum(budget_hist);pw=np.cumsum(budget_hist*np.arange(n+1))
  sorted_e=np.sort(e)
  for i in range(n):
   above=n-np.searchsorted(sorted_e,e[i],side='right')
   tied=np.searchsorted(sorted_e,e[i],side='right')-np.searchsorted(sorted_e,e[i],side='left')
   end=above+tied
   matched[i]=((pw[end]-pw[above]-above*(pc[end]-pc[above]))/tied+pc[n]-pc[end])/1600
  for i in range(n):
   for cut in CUTS:
    if qe[i]<=cut:own[i]+=1/40
   out[d,i,0]=e[i];out[d,i,1]=(seq[i]/1600-.075625)/.924375
   out[d,i,2]=(rev[i]/1600-.075625)/.924375
   out[d,i,3]=(fb[i]*own[i]-.075625)/.924375
   out[d,i,4]=matched[i]
   out[d,i,5]=(2-qb[i]-qe[i])/2
   out[d,i,6]=min(1-qb[i],1-qe[i]);out[d,i,7]=own[i];out[d,i,8]=np.sqrt((1-qb[i])*(1-qe[i]))
 return out
