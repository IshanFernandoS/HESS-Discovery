"""Compare all 66 cells against the current Table S33 reference values."""
from pathlib import Path
import pandas as pd
R=Path(__file__).resolve().parents[1]

def main():
 targets=pd.read_csv(R/'01_input_inventory/prior_manuscript_table_S33_targets.csv');a=pd.read_csv(R/'02_baseline_reproduction/full_method_baselines.csv');rows=[]
 for row in targets.itertuples():
  cohort='B_Yfree_six' if row.field.endswith('_B') else 'A_nine';col=row.field[:-2] if row.field.endswith(('_A','_B')) else row.field;value=a[(a.method==row.method)&(a.cohort==cohort)][col].iloc[0];tolerance=.005 if row.field.endswith('_percent') else .00005;agrees=abs(value-row.reported_value)<=tolerance
  rows.append(dict(method=row.method,field=row.field,reported_value=row.reported_value,recomputed_value=value,absolute_difference=abs(value-row.reported_value),rounding_agreement=agrees,pdf_page=row.pdf_page))
 d=pd.DataFrame(rows);d.to_csv(R/'02_baseline_reproduction/prior_manuscript_all_S33_cells.csv',index=False)
 bad=d[~d.rounding_agreement];assert len(d)==66 and len(bad)==0,bad.to_string(index=False)
 print('Current Table S33:',int(d.rounding_agreement.sum()),'of',len(d),'cells agree at displayed precision.')

if __name__=='__main__':main()
