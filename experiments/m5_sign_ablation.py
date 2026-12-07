"""Econometric sign ablation. Frozen paired pricing and audit of all chosen prices."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import gzip
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import warnings

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from experiments.m5_sign_cohort import OUT, STORES, panel_file, weekly
from experiments.comparison_v3.common import SEEDS, digest
from final_system.pipeline.estimators import ARIMAX, _model

SIMS=('gaussian','lag_0.75')
BRANCHES=('unrestricted','nonpositive')
TOL=1e-8


def read_states(folder,store):
    with gzip.open(OUT/folder/f'{store}.json.gz','rt',encoding='utf8') as f:
        return json.load(f)


def constrained_state(g,base):
    train=g.loc[g.split.eq('train')]
    qty=train.qty.where(train.observed_sales).to_numpy(dtype=float)
    price=train.price.to_numpy(dtype=float)
    par=np.array(base['params'])
    if par[1]<=0:
        return base,'already_feasible'
    model=_model(qty,price,base,ARIMAX)
    assert model.param_names==['intercept','x1','ar.L1','sigma2']
    # The exogenous-regressor parameter is unchanged by the SARIMAX parameter transform.
    np.testing.assert_allclose(model.untransform_params(par)[1],par[1],rtol=0,atol=1e-12)
    candidates=[]
    bounds=[(None,None),(None,0.),(None,None),(None,None)]
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        for beta in (0.,-max(.05,min(par[1],1.))):
            start=par.copy()
            start[1]=beta
            try:
                fit=model.fit(start_params=start,method='lbfgs',bounds=bounds,maxiter=150,
                              disp=False,cov_type='none')
                if (fit.mle_retvals['converged'] and np.isfinite(fit.llf) and
                        np.isfinite(fit.params).all() and fit.params[1]<=0 and fit.params[3]>0):
                    candidates.append((fit.llf,fit.params.copy(),'bounded_ML'))
            except (ValueError,RuntimeError,OverflowError,np.linalg.LinAlgError):
                continue
        # Explicitly estimate nuisance parameters on the boundary (also a feasible candidate).
        try:
            boundary=model.fit_constrained({'x1':0.},start_params=np.delete(par,1),disp=False,
                                           maxiter=150,cov_type='none')
            if (boundary.mle_retvals['converged'] and np.isfinite(boundary.llf) and
                    np.isfinite(boundary.params).all() and boundary.params[3]>0):
                candidates.append((boundary.llf,boundary.params.copy(),'boundary_ML'))
        except (ValueError,RuntimeError,OverflowError,IndexError,np.linalg.LinAlgError):
            pass
    if not candidates:
        raise RuntimeError(f'No converged constrained MLE for {g.sku.iloc[0]}')
    _,params,status=max(candidates,key=lambda v:v[0])
    assert params[1]<=0 and abs(params[2])<1 and params[3]>0
    return {**base,'params':params.tolist(),'price_slope':params[1]*base['qty_sd']/base['price_sd']}, status


def fit_bounded(args):
    cache,store=args
    threadpool_limits(limits=1)
    scope=pd.read_csv(OUT/'reconciled_scope'/f'{store}.csv')
    keep=set(scope.loc[scope.pricing_status.eq('eligible'),'sku'])
    old=read_states('free_for_pricing',store)
    data=weekly(cache,store)
    bounded,rows={},[]
    for sku,g in data.loc[data.sku.isin(keep)].groupby('sku',sort=True):
        base=old[sku]
        new,status=constrained_state(g,base)
        bounded[sku]=new
        multiplier=base['price_mean']/base['qty_mean']
        rows.append(dict(sku=sku,store=store,status=status,beta_free=base['params'][1],
                         beta_bound=new['params'][1],slope_free=base['price_slope'],slope_bound=new['price_slope'],
                         elasticity_ref_free=base['price_slope']*multiplier,
                         elasticity_ref_bound=new['price_slope']*multiplier))
    assert set(bounded)==keep
    with TemporaryDirectory(dir=OUT) as folder:
        path=Path(folder)
        with gzip.open(path/'states.gz','wt',encoding='utf8') as f:
            json.dump(bounded,f,allow_nan=False,separators=(',',':'))
        pd.DataFrame(rows).to_csv(path/'coeff.csv',index=False)
        (path/'states.gz').replace(OUT/'nonpositive'/f'{store}.json.gz')
        (path/'coeff.csv').replace(OUT/'coefficients'/f'{store}.csv')
    print(store,'bounded estimates',len(rows),flush=True)


def simulate(args):
    # Keep torch/SB3 out of the estimation workers.
    from experiments.comparison_v3.pricing_models import ArimaxAdapter,load_store,LagAdjustedKernelSimulator
    from experiments.comparison_v3.pricing import rollout
    cache,store=args
    threadpool_limits(limits=1)
    reference=cache/'v3'
    path=reference/'data/m5'/f'{store}_weekly.csv.gz'
    path.parent.mkdir(parents=True,exist_ok=True)
    if not path.exists():
        os.link(panel_file(cache,store),path)
    (reference/'arimax').mkdir(parents=True,exist_ok=True)
    free=read_states('free_for_pricing',store)
    bounded=read_states('nonpositive',store)
    (reference/'arimax'/f'{store}.json').write_text(json.dumps({'states':free}),encoding='utf8')
    series,gauss,excluded=load_store(reference,store)
    roster=sorted(series)
    assert set(roster)==set(bounded)
    scope=pd.read_csv(OUT/'reconciled_scope'/f'{store}.csv').set_index('sku')
    assert {x['sku']:x['reason'] for x in excluded}=={
        s:scope.loc[s,'pricing_status'] for s in free if s not in series}
    lag=LagAdjustedKernelSimulator(.75,ratio_limit=2.)
    lag.surfaces=gauss.surfaces

    class BoundAdapter(ArimaxAdapter):
        def feedback(self,row,price,qty):
            super().feedback(row,price,qty)
            # The ridge update is scalar and convex. Its constrained optimum is min(beta, 0).
            if self.state['params'][1]>0:
                c,_,phi,var=self.state['params']
                self.state={**self.state,'params':[c,0.,phi,var],'price_slope':0.}
            assert self.state['params'][1]<=0

    class FixedPrice:
        def __init__(self,p):
            self.p=p
        def reset(self,sku):
            pass
        def grid(self,row,current):
            return self.p
        def feedback(self,row,price,qty):
            pass

    adapters=[ArimaxAdapter(free,roster),BoundAdapter(bounded,roster)]
    dir_out=OUT/'actions'/store
    dir_out.mkdir(parents=True,exist_ok=True)
    for seed in SEEDS:
        for label,sim in zip(SIMS,[gauss,lag]):
            target=dir_out/f'{label}_seed{seed}.npz'
            stamp=target.with_suffix('.json')
            ident={'store':store,'seed':seed,'simulator':label,'free_sha':digest(OUT/'free_for_pricing'/f'{store}.json.gz'),
                   'bounded_sha':digest(OUT/'nonpositive'/f'{store}.json.gz'),'program':digest(Path(__file__)),
                   'panel':digest(panel_file(cache,store))}
            if stamp.is_file() and target.is_file():
                marker=json.loads(stamp.read_text(encoding='utf8'))
                if marker['identity']==ident and marker['sha256']==digest(target):
                    continue
            prices=np.empty((2,len(roster),20))
            qty=np.empty_like(prices)
            controls=np.empty((len(roster),2))
            limits=np.empty((len(roster),2))
            for i,sku in enumerate(roster):
                item=series[sku]
                surface=sim.surfaces[sku]
                limits[i]=(surface.price_min,surface.price_max)
                for j,agent in enumerate(adapters):
                    total,records=rollout(item,sim,'arimax_grid',agent,None,seed,split='test',horizon=20)
                    assert len(records)==20
                    prices[j,i]=[x['price'] for x in records]
                    qty[j,i]=[x['simulated_qty'] for x in records]
                    assert np.isclose(np.dot(prices[j,i],qty[j,i]),total,rtol=1e-12,atol=1e-9)
                controls[i,0]=rollout(item,sim,'fixed_upper',None,None,seed,split='test',log=False)[0]
                controls[i,1]=rollout(item,sim,'arimax_grid',FixedPrice(prices[0,i,0]),None,seed,
                                      split='test',log=False)[0]
            assert np.isfinite(prices).all() and np.isfinite(qty).all() and np.isfinite(controls).all()
            weeks=np.array([str(d.date()) for d in series[roster[0]].dates[series[roster[0]].test_start:][:20]])
            with TemporaryDirectory(dir=dir_out) as folder:
                tmp=Path(folder)/'actions.npz'
                np.savez_compressed(tmp,sku=np.array(roster),week=weeks,prices=prices,units=qty,
                                    bounds=limits,controls=controls,branches=np.array(BRANCHES))
                sha=digest(tmp)
                tmp.replace(target)
                marker=Path(folder)/'stamp.json'
                marker.write_text(json.dumps({'identity':ident,'sha256':sha},indent=2),encoding='utf8')
                marker.replace(stamp)
            print(store,seed,label,len(roster),'done',flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=['fit','simulate'])
    p.add_argument('--cache',required=True,type=Path)
    p.add_argument('--workers',default=4,type=int)
    a=p.parse_args()
    for name in ['nonpositive','coefficients','actions']:
        (OUT/name).mkdir(parents=True,exist_ok=True)
    with ProcessPoolExecutor(a.workers) as pool:
        list(pool.map(fit_bounded if a.mode=='fit' else simulate,[(a.cache,s) for s in STORES]))


if __name__=='__main__':
    main()
