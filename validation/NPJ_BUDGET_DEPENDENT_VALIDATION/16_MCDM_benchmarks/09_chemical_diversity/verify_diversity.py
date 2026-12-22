"""Independent exhaustive-subset check of fractional-boundary expectations."""
from analyse_diversity import *
from itertools import combinations
def main():
 inc=np.array([[1,1,1,0,0],[1,1,0,1,0],[1,0,1,0,1],[0,1,1,1,0],[0,1,0,1,1],[0,0,1,1,1]])
 shared=inc@inc.T;dist=1-shared/(6-shared);np.fill_diagonal(dist,0)
 H=np.array([True,False,False,False,False,False]);T=~H;r=2;ids=np.flatnonzero(T);sets=[np.r_[np.flatnonzero(H),q] for q in combinations(ids,r)]
 expected_cov=np.mean([inc[z].any(0).sum() for z in sets]);np.testing.assert_allclose(cover(csr_matrix(inc.T),H,T,r),expected_cov,atol=1e-12)
 expected_div=np.mean([np.mean([dist[i,j] for i,j in combinations(z,2)]) for z in sets]);p=r/T.sum();pair=(dist[np.ix_(H,H)].sum()/2+p*dist[np.ix_(H,T)].sum()+r*(r-1)/(T.sum()*(T.sum()-1))*dist[np.ix_(T,T)].sum()/2)/3
 np.testing.assert_allclose(pair,expected_div,atol=1e-12)
 for values in [np.arange(6)/6,np.array([.2,.2,.3,.4,.9,.1]),np.ones(6)]:np.testing.assert_allclose(expected_min(values,H,T,r),np.mean([min(values[z]) for z in sets]),atol=1e-12)
 (M/'09_chemical_diversity/verification.json').write_text(json.dumps({'passed':True,'independent_exhaustive_subsets':len(sets),'checks':['hypergeometric category coverage','pair-inclusion Jaccard expectation','three order-statistic minimum cases']},indent=2));print('Diversity expectations verified against exhaustive 6-choose-3 subsets')
if __name__=='__main__':main()
