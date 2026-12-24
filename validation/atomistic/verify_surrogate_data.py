"""Recompute the surrogate-model EFA values and rank statistics from the stored energies.

Checks:
  - HEC7-HEC11: 200 configuration energies per composition (50 compositions)
    reproduce the stored MACE-MP and CHGNet EFA, and the order-specific
    Spearman correlations with the GNN;
  - HEC6 representative benchmark: every stored EFA for each ensemble size and
    lattice parameter;
  - HEC6 standardized AFLOW-POCC comparison: degeneracy-weighted EFA for both models;
  - every structure listed in the three manifests is present in configurations.tar.gz;
  - the inputs to the external-rank figure (loaded through its plotting script).
No model inference is run.

Usage: python verify_surrogate_data.py
"""
from pathlib import Path
import importlib.util, json, tarfile
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT=Path(__file__).resolve().parent
FV=ROOT/'foundation_efa_validation'
BASE=FV/'representative_ensembles'

def main():
    e=pd.read_csv(BASE/'data/configuration_energies.csv',float_precision='round_trip')
    results=pd.read_csv(BASE/'data/external_efa.csv',float_precision='round_trip').set_index('composition')
    assert len(e)==10000 and len(results)==50
    errors=[]
    for comp,g in e.groupby('composition'):
        assert len(g)==200
        for model in ['MACE','CHGNet']:
            values=g[model+'_energy_per_atom'].to_numpy()
            assert np.isfinite(values).all()
            value=1/np.std(values,ddof=1)
            stored=float(results.loc[comp,model+'_EFA'])
            np.testing.assert_allclose(value,stored,rtol=1e-9,atol=1e-8)
            errors.append(abs(value-stored))
    metrics=pd.read_csv(BASE/'tables/order_specific_metrics.csv').set_index('cation_order')
    for n in range(7,12):
        g=results[results.cation_order==n]
        for model in ['MACE','CHGNet']:
            rho=spearmanr(g.GNN_EFA,g[model+'_EFA']).statistic
            np.testing.assert_allclose(rho,metrics.loc['HEC'+str(n),model+'_spearman'],atol=1e-12,rtol=0)

    h=BASE/'hec6_representative_benchmark'
    he=pd.read_csv(h/'data/hec6_representative_configuration_energies.csv',float_precision='round_trip')
    hr=pd.read_csv(h/'data/hec6_representative_efa.csv',float_precision='round_trip')
    assert len(he)==17600 and he.composition.nunique()==22
    for r in hr.itertuples():
        g=he[(he.composition==r.composition)&(he.ensemble_label==r.ensemble_label)&
             (he.lattice_parameter_A==r.lattice_parameter_A)].sort_values('sampling_index').head(r.N)
        assert len(g)==r.N
        np.testing.assert_allclose(1/np.std(g[r.model+'_energy_per_atom'],ddof=1),r.EFA_rep,rtol=1e-9,atol=1e-8)
    pocc_rows={}
    for model in ['mace','chgnet']:
        d=pd.read_csv(FV/f'data/{model}_hec6_new_pocc.csv',float_precision='round_trip')
        target=pd.read_csv(FV/f'data/hec6_{model}_efa_vs_dft.csv',float_precision='round_trip').set_index('composition')
        assert d.status.eq('ok').all() and len(target)==22
        pocc_rows[model]=len(d)
        for comp,g in d.groupby('composition'):
            weights=g.degeneracy.to_numpy();energy=g.energy_per_atom_eV.to_numpy()
            mean=np.sum(weights*energy)/weights.sum()
            efa=1/np.sqrt(np.sum(weights*(energy-mean)**2)/(weights.sum()-1))
            np.testing.assert_allclose(efa,target.loc[comp,model.upper()+'_EFA'],rtol=1e-9,atol=1e-8)
    seen=set()
    with tarfile.open(FV/'configurations.tar.gz','r:gz') as tar:
        for member in tar:
            assert member.isfile()
            assert '..' not in Path(member.name).parts and not Path(member.name).is_absolute()
            seen.add(member.name)
    assert len(seen)==39502
    referenced=set()
    for manifest in [BASE/'data/structure_manifest.csv',
                     h/'data/hec6_representative_structure_manifest.csv',
                     FV/'data/hec6_new_pocc_configuration_manifest.csv']:
        paths=set(pd.read_csv(manifest).structure_path)
        assert paths<=seen
        referenced.update(paths)
    assert referenced==seen, 'Every stored structure must correspond to an energy/configuration record'
    mace=pd.read_csv(FV/'data/mace_hec6_new_pocc.csv')
    chgnet=pd.read_csv(FV/'data/chgnet_hec6_new_pocc.csv')
    keys=['composition','structure_path']
    assert not mace.duplicated(keys).any() and not chgnet.duplicated(keys).any()
    assert set(map(tuple,mace[keys].to_numpy()))==set(map(tuple,chgnet[keys].to_numpy()))
    script=BASE/'scripts/plot_external_rank_validation.py'
    spec=importlib.util.spec_from_file_location('external_rank_validation',script)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    order,pairs,benchmark,checks=module.load_verified()
    report={'passed':True,'higher_order_compositions':50,'higher_order_energy_rows':len(e),
            'higher_order_max_EFA_absolute_difference':max(errors),
            'HEC6_compositions':22,'HEC6_representative_energy_rows':len(he),
            'HEC6_representative_EFA_rows_verified':len(hr),'HEC6_POCC_energy_rows_by_model':pocc_rows,
            'structure_files_in_archive':len(seen),'external_rank_figure_inputs':'passed'}
    print(json.dumps(report,indent=2))

if __name__=='__main__':main()
