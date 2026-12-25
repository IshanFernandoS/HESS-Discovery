"""Exact original threshold-grid ranking kernels extracted without changing logic."""
import numpy as np
from numba import njit
CUTS=np.linspace(.05,.50,40)

@njit(cache=True)
def rankfrac(v):
    idx=np.argsort(-v)
    q=np.empty(len(v))
    i=0
    while i<len(v):
        j=i+1
        while j<len(v) and v[idx[j]]==v[idx[i]]:j+=1
        for k in range(i,j):q[idx[k]]=(i+j)/2/len(v)
        i=j
    return q

@njit(cache=True)
def all_counts(b,e):
    qb=rankfrac(b);out=np.zeros(len(b),np.int64)
    for alpha in CUTS:
        kept=np.where(qb<=alpha)[0]
        if len(kept):
            qe=rankfrac(e[kept])
            for k in range(len(kept)):
                for eta in CUTS:
                    if qe[k]<=eta:out[kept[k]]+=1
    return out
