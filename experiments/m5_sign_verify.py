"""Independently replay sampled test episodes using scalar grid scoring and the original kernel."""
import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from experiments.m5_sign_ablation import BRANCHES,SIMS,read_states
from experiments.m5_sign_cohort import OUT,STORES,weekly
from experiments.pricing_simulator import KernelDemandSimulator,LagAdjustedKernelSimulator
from final_system.engine import _price_point
from final_system.feedback import update_arimax


def check(cache):
    threadpool_limits(1)
    checked=0
    max_qty_err=0.
    checked_skus=set()
    for store in STORES:
        panel=weekly(cache,store)
        coeff=pd.read_csv(OUT/'coefficients'/f'{store}.csv')
        keys=[coeff.loc[coeff.beta_free.gt(0),'sku'].iloc[0],coeff.loc[coeff.beta_free.lt(0),'sku'].iloc[0]]
        if store=='TX_1':
            keys.append('FOODS_1_087@TX_1')
        with np.load(OUT/'actions'/store/'lag_0.75_seed42.npz',allow_pickle=False) as z:
            diff=np.flatnonzero((z['prices'][0]!=z['prices'][1]).any(axis=1))
            if diff.size:
                keys.append(str(z['sku'][diff[0]]))
        keys=sorted(set(keys))
        checked_skus.update(keys)
        small=panel.loc[panel.sku.isin(keys)]
        gauss=KernelDemandSimulator().fit(small)
        lag=LagAdjustedKernelSimulator(.75,ratio_limit=2.)
        lag.surfaces=gauss.surfaces
        bases=[read_states(x,store) for x in ['free_for_pricing','nonpositive']]
        for name,sim in zip(SIMS,[gauss,lag]):
            with np.load(OUT/'actions'/store/f'{name}_seed42.npz',allow_pickle=False) as z:
                sku_list=z['sku'].tolist()
                price_array=z['prices']
                qty_array=z['units']
            for sku in keys:
                i=sku_list.index(sku)
                g=small[small.sku.eq(sku)].sort_values('week')
                test=g[g.split.eq('test')].iloc[:20]
                prev=g[g.week.lt(test.week.iloc[0])].iloc[-1]
                for j,branch in enumerate(BRANCHES):
                    base=bases[j][sku]
                    low,high=base['price_min'],base['price_max']
                    key_seed=int.from_bytes(hashlib.sha256(sku.encode()).digest()[:4],'little')
                    rng=np.random.default_rng(np.random.SeedSequence([42,key_seed,0]))
                    last_q,last_p=prev.qty,prev.price
                    current=float(np.clip(last_p,low,high))
                    samples=[]
                    state=base
                    for t,row in enumerate(test.itertuples(index=False)):
                        points=np.unique(np.r_[np.linspace(low,high,41),current])
                        history=SimpleNamespace(qty=last_q,price=last_p)
                        rev=np.array([_price_point(state,history,x)['expected_revenue'] for x in points])
                        options=points[rev.max()-rev<=1e-8]
                        action=min(options,key=lambda v:(abs(v-current),v))
                        context=dict(qty_lag_1=last_q,price_lag_1=last_p,event_days=row.event_days,snap_days=row.snap_days)
                        y=sim.sample(sku,action,row.week,rng,context)
                        np.testing.assert_allclose(action,price_array[j,i,t],rtol=0,atol=1e-9)
                        np.testing.assert_allclose(y,qty_array[j,i,t],rtol=1e-9,atol=1e-8)
                        max_qty_err=max(max_qty_err,abs(y-qty_array[j,i,t]))
                        samples.append(SimpleNamespace(week=row.week.date(),qty=y,price=action,
                                                       previous_qty=last_q,previous_price=last_p))
                        state,_=update_arimax(base,samples)
                        if branch=='nonpositive':
                            c,b,phi,v=state['params']
                            state={**state,'params':[c,min(b,0.),phi,v]}
                        last_q,last_p,current=y,action,action
                        checked+=1
    record=dict(seed=42,distinct_skus=len(checked_skus),skus=sorted(checked_skus),decisions_verified=checked,
                max_absolute_qty_difference=max_qty_err,checks='scalar price grid and original non-vectorized kernel; both simulators, both policies')
    (OUT/'independent_check.json').write_text(json.dumps(record,indent=2)+'\n',encoding='utf8')
    print(checked,'decisions',len(checked_skus),'series',max_qty_err)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cache',required=True,type=Path)
    check(p.parse_args().cache)

