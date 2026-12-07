"""Retry solver failures with matching, independently published train-only V2 initial values.
The strict V3 results are kept intact. The rule applies to every numerical failure and does
not read the target count, test revenues, validation outcomes or coefficient signs.
"""
import argparse
import gzip
import json
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from experiments.m5_sign_cohort import OUT,STORES,REASONS,exclusion,weekly
from experiments.comparison_v3.common import ROOT,digest
from final_system.pipeline.estimators import _model,ARIMAX,MAXITER

V2_BUNDLE='66efdc5689eb3086a0472e3e2c6d0cbd3cf4a10dde7143fe5afbaf2f624bdf91'


def recover(cache):
    threadpool_limits(limits=1)
    manifest=json.loads((ROOT/'final_system/runtime/models/manifest.json').read_text(encoding='utf8'))
    assert manifest['config']['m5_fit']['scope']=='train_only'
    bundle=ROOT/'final_system/runtime/models'/f'models-{V2_BUNDLE}.json.gz'
    assert digest(bundle)==V2_BUNDLE
    with gzip.open(bundle) as f:
        source=json.load(f)['m5']
    for name in ['reconciled_scope','free_for_pricing']:
        (OUT/name).mkdir(parents=True,exist_ok=True)
    retry,frames=[],[]
    for store in STORES:
        frame=pd.read_csv(OUT/'scope'/f'{store}.csv')
        with gzip.open(OUT/'unrestricted'/f'{store}.json.gz','rt') as f:
            states=json.load(f)
        frame['strict_forecast_status']=frame.forecast_status
        frame['strict_pricing_status']=frame.pricing_status
        failures=frame[frame.forecast_status.isin(['not_converged','fit_failed'])]
        panel=weekly(cache,store) if len(failures) else None
        for i,row in failures.iterrows():
            sku=row.sku
            old=source[sku]['arimax']
            record=dict(sku=sku,store=store,strict_status=row.forecast_status,
                        has_train_only_start=old is not None,retry_status='no_V2_state')
            if old is not None:
                g=panel[panel.sku.eq(sku)]
                train=g[g.split.eq('train')]
                q=train.qty.where(train.observed_sales).to_numpy()
                p=train.price.to_numpy()
                obs=np.isfinite(q)
                state=dict(qty_mean=q[obs].mean(),qty_sd=q[obs].std(),price_mean=p[obs].mean(),
                           price_sd=p[obs].std(),price_min=p[obs].min(),price_max=p[obs].max())
                for name in state:
                    np.testing.assert_allclose(state[name],old[name],rtol=1e-10,atol=1e-12)
                model=_model(q,p,state,ARIMAX)
                with warnings.catch_warnings():
                    warnings.simplefilter('ignore')
                    fit=model.fit(start_params=old['params'],disp=False,maxiter=MAXITER)
                good=fit.mle_retvals['converged'] and np.isfinite(fit.params).all()
                record.update(retry_status='converged' if good else 'not_converged',
                              iterations=fit.mle_retvals['iterations'],llf=fit.llf)
                if good:
                    state.update(params=fit.params.tolist(),price_slope=float(fit.params[1]*state['qty_sd']/state['price_sd']))
                    states[sku]=state
                    frame.loc[i,'forecast_status']='ok'
                    frame.loc[i,'pricing_status']=exclusion(g)
            retry.append(record)
        frames.append(frame)
        frame.to_csv(OUT/'reconciled_scope'/f'{store}.csv',index=False)
        with gzip.open(OUT/'free_for_pricing'/f'{store}.json.gz','wt',encoding='utf8') as f:
            json.dump(states,f,allow_nan=False,separators=(',',':'))
    pd.DataFrame(retry).to_csv(OUT/'optimizer_retry.csv',index=False)
    full=pd.concat(frames,ignore_index=True)
    flags=full.pricing_status.eq('eligible')
    full.loc[flags,['sku','strict_pricing_status']].sort_values('sku').to_csv(OUT/'pricing_roster.csv',index=False)
    c=json.loads((OUT/'cohort.json').read_text())
    c.update(forecast_fit=int(full.forecast_status.eq('ok').sum()),pricing_eligible=int(flags.sum()),
             exclusions={k:int(full.pricing_status.eq(k).sum()) for k in REASONS},
             roster_csv_sha256=digest(OUT/'pricing_roster.csv'),v2_start_file=V2_BUNDLE,
             original_id_list_available=False)
    assert c['forecast_fit']-c['pricing_eligible']==sum(c['exclusions'].values())
    (OUT/'cohort_reconciled.json').write_text(json.dumps(c,indent=2),encoding='utf8')
    print(json.dumps(c))


if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('--cache',required=True,type=Path)
    recover(a.parse_args().cache)

