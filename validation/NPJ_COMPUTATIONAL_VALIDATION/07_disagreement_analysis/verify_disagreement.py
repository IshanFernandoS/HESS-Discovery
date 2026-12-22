"""Check shortlist integrity, rank conventions, full-universe conditioning and pair counts."""
from pathlib import Path
import math,json
import pandas as pd
import numpy as np
D=Path(__file__).resolve().parent;R=D.parent
def metals(c):
 import re
 return set(re.findall('[A-Z][a-z]?',c.split(')')[0]))
def main():
 s=pd.read_csv(D/'matched_budget_memberships.csv').set_index(['pool','Composition'])
 full=s.loc['full_pool'];yf=s.loc['Y_free_frozen_priority']
 assert len(full)==3301 and not any('Y' in metals(c) for c in yf.index)
 cols=[c for c in full if c.startswith(('priority_','P_'))]
 np.testing.assert_allclose(full.loc[yf.index,cols],yf[cols],rtol=0,atol=0)
 counts=pd.read_csv(D/'pair_count_summary.csv')
 for x in counts.itertuples():assert x.all_single_swaps==math.comb(12,x.order)*x.order*(12-x.order)//2
 pairs=pd.read_csv(D/'all_single_substitution_pairs.csv');assert len(pairs)==55968
 shortlist=pd.read_csv(R/'reports/08_FUTURE_EXPERIMENTAL_SHORTLIST.csv');recs=pd.read_csv(D/'recommended_pairs.csv')
 assert len(shortlist)==shortlist.Composition.nunique()==6 and len(recs)==3
 assert set(shortlist.Composition)==set(recs.A)|set(recs.B)
 for x in recs.itertuples():
  a,b=metals(x.A),metals(x.B);assert len(a)==len(b)==x.order and len(a-b)==len(b-a)==1 and 'Y' not in a|b
  np.testing.assert_allclose(full.at[x.A,'Joint index']-full.at[x.B,'Joint index'],x.delta_index,atol=1e-12)
 historical=pd.read_csv(D/'historical_sixteen_fixed_budget_pairs.csv');assert len(historical)==16
 reference=Path.home()/'HEC_followup_20261220/HEC_next_runs/results/one_substitution_pairs.csv'
 if reference.exists():
  old=pd.read_csv(reference);old=old[old.order.eq(9)&old.opposed_at_fixed_budget]
  assert {frozenset((r.A,r.B)) for r in historical.itertuples()}=={frozenset((r.A_joint_higher,r.B_joint_lower)) for r in old.itertuples()}
 h=pairs[pairs.Y_free & pairs.order.eq(9) & pairs.joint_vs_EFA_reversal];assert len(h)==112 and (h['delta_Minimum percentile']>0).all()
 out={'passed':True,'candidate_universe':len(full),'all_single_substitution_pairs':len(pairs),'shortlisted_unique_candidates':len(shortlist),'intact_pairs':len(recs),'historical_fixed_budget_pairs':len(historical),'Yfree_HEC9_index_EFA_reversals':len(h),'minimum_agrees_with_index_on_those_reversals':int((h['delta_Minimum percentile']>0).sum())}
 (D/'verification.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
if __name__=='__main__':main()
