"""Replay the original preference-validation input protocol without model fitting."""
import importlib
import sys
import numpy as np
import pandas as pd


def prepare_masks(work):
    base=work/'validation/NPJ_BUDGET_DEPENDENT_VALIDATION/16_MCDM_benchmarks'
    sys.path.insert(0,str(base/'05_weight_sensitivity'))
    sys.path.insert(0,str(base/'08_candidate_pool_sensitivity'))
    module=importlib.import_module('run_pool_mcdm')
    full,raw,criteria,frame,focus=module.load()
    groups={int(n):g.index.to_numpy() for n,g in full.groupby('n_metals')}
    master=pd.read_csv(base.parent/'02_experimental_endpoints/master_observations.csv')
    mandatory=set(pd.Index(full.Composition).get_indexer(master.Composition.unique()))
    assert -1 not in mandatory
    rng=np.random.default_rng(20261221)
    output=base/'08_candidate_pool_sensitivity'
    for fraction in [.25,.50,.75,.90]:
        masks=[]
        for draw in range(1000):
            keep=np.zeros(len(full),bool)
            for order,ids in groups.items():
                wanted=max(1,int(np.ceil(fraction*len(ids))))
                fixed=np.array([i for i in ids if i in mandatory],int)
                eligible=ids[~np.isin(ids,fixed)]
                keep[fixed]=True
                keep[rng.choice(eligible,size=max(0,wanted-len(fixed)),replace=False)]=True
            masks.append(keep)
            # The original analysis draws this shared tie-priority vector after
            # each mask. Scoring consumes no RNG; advance the identical stream.
            rng.random(len(full))
        np.savez_compressed(output/f'deletion_masks_{fraction:.2f}.npz',masks=np.stack(masks),compositions=full.Composition.to_numpy(dtype=str))
    metalsets=[set(module.re.findall('[A-Z][a-z]?',c.split(')')[0])) for c in full.Composition]
    keep=np.array([module.BASE<=s for s in metalsets])
    full_scores=module.calc(raw,criteria,groups,np.ones(len(full),bool))
    local_scores=module.calc(raw,criteria,groups,keep)
    six=master[master.this_work]
    ids=pd.Index(full.Composition).get_indexer(six.Composition)
    assert keep[groups[9]].sum()==4 and keep[groups[10]].sum()==6
    rows=[dict(method=method,n_HEC9=4,n_HEC10=6,n_measured=6,
               rho=module.rho(local_scores[method][ids],six.r_min.to_numpy()),
               original_rho=module.rho(full_scores[method][ids],six.r_min.to_numpy())) for method in module.METHODS]
    pd.DataFrame(rows).to_csv(output/'backbone_six_specimen_comparison.csv',index=False)
