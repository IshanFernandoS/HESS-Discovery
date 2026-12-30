"""Reproduce the retained N=200 HEC6 representative EFA and rank tables."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / 'foundation_efa_validation/representative_ensembles/hec6_representative_benchmark'
DATA, TAB = BASE/'data', BASE/'tables'




def efa(vals):
    vals = np.asarray(vals, float)
    return float(1.0 / np.std(vals, ddof=1)) if len(vals) > 1 and np.std(vals, ddof=1) > 0 else np.nan



def main():
    energy = pd.read_csv(DATA/'hec6_representative_configuration_energies.csv', float_precision='round_trip')
    assert len(energy)==4400 and energy.composition.nunique()==22
    assert energy.ensemble_label.eq('primary').all() and energy.lattice_parameter_A.eq(4.5).all()
    rows=[]
    for comp, group in energy.groupby('composition', sort=False):
        assert len(group)==200
        for model in ['MACE','CHGNet']:
            rows.append(dict(composition=comp,model=model,ensemble_label='primary',lattice_parameter_A=4.5,N=200,n_available=200,EFA_rep=efa(group[model+'_energy_per_atom'])))
    result=pd.DataFrame(rows)
    result.to_csv(DATA/'hec6_representative_efa.csv',index=False,float_format='%.17g')
    reference=energy.groupby('composition').reference_DFT_EFA.first()
    wide=result.pivot(index='composition',columns='model',values='EFA_rep').loc[reference.index]
    metrics=[dict(model=model,n=22,N=200,lattice_parameter_A=4.5,spearman=spearmanr(reference,wide[model]).statistic) for model in ['MACE','CHGNet']]
    consensus=(wide.MACE.rank(ascending=False,method='average')+wide.CHGNet.rank(ascending=False,method='average'))/2
    metrics.append(dict(model='external_consensus_rank',n=22,N=200,lattice_parameter_A=4.5,spearman=spearmanr(-reference.rank(ascending=False,method='average'),-consensus).statistic))
    TAB.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(metrics).to_csv(TAB/'hec6_representative_metrics_by_N.csv',index=False,float_format='%.17g')
    regenerated=dict(Method='Regenerated HEC6 POCC configurations + ML energies')
    representative=dict(Method='representative B1 ensemble, N=200')
    for model,filename,column in [('MACE','hec6_mace_efa_vs_dft.csv','MACE_EFA'),('CHGNet','hec6_chgnet_efa_vs_dft.csv','CHGNET_EFA')]:
        values=pd.read_csv(ROOT/'foundation_efa_validation/data'/filename,float_precision='round_trip')
        regenerated[model+' Spearman']=spearmanr(values.DFT_EFA,values[column]).statistic
        representative[model+' Spearman']=spearmanr(reference,wide[model]).statistic
    pd.DataFrame([regenerated,representative]).to_csv(TAB/'hec6_representative_vs_regenerated_pocc.csv',index=False,float_format='%.17g')
    print('Reproduced the reported HEC6 representative EFA and rank comparisons.')

if __name__=='__main__':main()
