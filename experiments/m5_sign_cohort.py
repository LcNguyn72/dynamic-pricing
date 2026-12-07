"""Rebuild V3's M5 train-only estimator and pricing eligibility from the frozen V2 release."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import zipfile

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from experiments.comparison_v3.common import ROOT, digest
from experiments.phase5_data import WEEKLY_COLUMNS, CALENDAR_COLUMNS
from final_system.pipeline.estimators import ARIMAX, fit_series

OUT = ROOT/'experiments/report/m5_arimax_sign'
V2_SHA = 'f7341149c5291a44d92853fbd04648a50e3859b4c825ca086a7584464c9a2f6e'
STORES = ['CA_1','CA_2','CA_3','CA_4','TX_1','TX_2','TX_3','WI_1','WI_2','WI_3']
REASONS = ['no_kernel_surface','no_train_episode_with_12_past_weeks',
           'missing_pretest_history','missing_prevalidation_history']


def panel_file(cache,store):
    return Path(cache)/f'{store}_weekly.csv.gz'


def weekly(cache,store):
    return pd.read_csv(panel_file(cache,store),dtype={'sku':str},parse_dates=['week'])


def established_panel(archive,cache,store):
    # Preserve the CSV write/read in comparison_v3.data.prepare and .weekly:
    # changing rounding even slightly can change near-boundary optimizer convergence.
    with zipfile.ZipFile(archive) as z:
        name=f'final_system/runtime/prepared/m5/weekly_{store}.csv'
        with z.open(name) as source:
            data=pd.read_csv(source,usecols=[*WEEKLY_COLUMNS,'priced_days'],parse_dates=['week'],
                             dtype={'sku':str,**{c:'uint8' for c in (*CALENDAR_COLUMNS,'priced_days')}})
    assert data.observed_sales.eq(data.pop('priced_days').eq(7)).all()
    data=data.sort_values(['sku','week']).reset_index(drop=True)
    assert not data.duplicated(['sku','week']).any()
    assert data.week.dt.dayofweek.eq(0).all()
    count=data.groupby(['sku','split']).size().unstack()
    assert count.train.eq(193).all() and count.validation.eq(42).all() and count.test.eq(42).all()
    target=panel_file(cache,store)
    data.to_csv(target,index=False,compression={'method':'gzip','compresslevel':1})
    return weekly(cache,store)


def exclusion(g):
    train=g.loc[g.split.eq('train')]
    observed=train.loc[train.observed_sales]
    if len(observed)<12 or observed.price.nunique()<2:
        return REASONS[0]
    prices=g.price.to_numpy()
    n=len(train)
    valid=(np.isfinite(prices)&(prices>0)).astype(int)
    windows=np.lib.stride_tricks.sliding_window_view(valid,12)
    if not (windows[:n-20-12+1].sum(axis=1)==12).any():
        return REASONS[1]
    test=int(g.split.ne('test').sum())
    if not np.isfinite(prices[test-12:test]).all():
        return REASONS[2]
    if not np.isfinite(prices[n-12:n]).all():
        return REASONS[3]
    return 'eligible'


def fit_store(args):
    store,archive,cache=args
    threadpool_limits(limits=1)
    panel=established_panel(archive,cache,store)
    rows,states=[],{}
    for sku,g in panel.groupby('sku',sort=True):
        train=g.loc[g.split.eq('train')]
        q=train.qty.where(train.observed_sales).to_numpy(dtype=float)
        state,status=fit_series(q,train.price.to_numpy(dtype=float),ARIMAX)
        reason=exclusion(g) if state is not None else 'not_fitted'
        rows.append(dict(store=store,sku=sku,forecast_status=status,pricing_status=reason))
        if state is not None:
            states[sku]=state
    with TemporaryDirectory(dir=OUT) as t:
        temp=Path(t)
        with gzip.open(temp/'states.json.gz','wt',encoding='utf8') as f:
            json.dump(states,f,allow_nan=False,separators=(',',':'))
        pd.DataFrame(rows).to_csv(temp/'scope.csv',index=False)
        (temp/'states.json.gz').replace(OUT/'unrestricted'/f'{store}.json.gz')
        (temp/'scope.csv').replace(OUT/'scope'/f'{store}.csv')
    print(store,'forecast fits',len(states),'pricing eligible',sum(x['pricing_status']=='eligible' for x in rows),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--v2-zip',type=Path,required=True)
    p.add_argument('--cache',type=Path,required=True)
    p.add_argument('--workers',type=int,default=4)
    args=p.parse_args()
    assert digest(args.v2_zip)==V2_SHA
    args.cache.mkdir(parents=True,exist_ok=True)
    for name in ['scope','unrestricted']:
        (OUT/name).mkdir(parents=True,exist_ok=True)
    with ProcessPoolExecutor(args.workers) as pool:
        list(pool.map(fit_store,[(s,args.v2_zip,args.cache) for s in STORES]))
    df=pd.concat([pd.read_csv(OUT/'scope'/f'{s}.csv') for s in STORES],ignore_index=True)
    assert len(df)==29069 and df.sku.nunique()==len(df)
    counts=df.pricing_status.value_counts().to_dict()
    roster=sorted(df.loc[df.pricing_status.eq('eligible'),'sku'])
    pd.DataFrame({'sku':roster}).to_csv(OUT/'roster.csv',index=False)
    result=dict(candidates=len(df),forecast_fit=int(df.forecast_status.eq('ok').sum()),
        pricing_eligible=len(roster),expected_forecast_fit=18246,expected_pricing=18055,
        exclusions={key:int(counts.get(key,0)) for key in REASONS},v2_sha256=V2_SHA,
        roster_csv_sha256=digest(OUT/'roster.csv'))
    assert result['forecast_fit']-len(roster)==sum(result['exclusions'].values())
    (OUT/'cohort.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf8')
    print(json.dumps(result),flush=True)


if __name__=='__main__':
    main()
