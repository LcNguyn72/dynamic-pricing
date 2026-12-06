"""Frozen chronological M5 forecast audit. Use --v2-zip and --external-m5.
Scores only the fixed models named in test_reuse_ppo_protocol.json.
"""
import argparse
from datetime import timedelta
import gzip
import hashlib
import json
from pathlib import Path
import zipfile

import numpy as np
import pandas as pd

from experiments.comparison_v3.common import ROOT, digest

PROTOCOL = Path(__file__).with_name('test_reuse_ppo_protocol.json')
SPEC = json.loads(PROTOCOL.read_text(encoding='utf-8'))
OUT = ROOT/'experiments/report/test_reuse_ppo_budget'
MODELS = SPEC['forecast']['models']
# Git LFS pointer published by the competition organizers at this revision.
OFFICIAL_SALES = '73773250dd7f7464f7a1bf3a54874dc7fc8cbb49885cd0bf1efe09bf48fd930d'
OFFICIAL_POINTER = ('https://raw.githubusercontent.com/Mcompetitions/M5-methods/'
                    '1953966081962a4d81c99c3d22ac79dbec6bf60b/Dataset/sales_test_evaluation.csv')


def keyed(frame):
    frame['sku'] = frame.item_id+'@'+frame.store_id
    return frame.set_index('sku',verify_integrity=True)


def get_external(z):
    day1 = pd.Timestamp('2011-01-29')
    first = pd.Timestamp('2016-05-23')
    calendar = pd.read_csv(z.open('calendar.csv'),parse_dates=['date']).set_index('date',verify_integrity=True)
    assert (first-day1).days+1 == 1942
    sales = keyed(pd.read_csv(z.open('sales_test_evaluation.csv')))
    overlap_cols = [f'd_{d}' for d in range(1935,1942)]
    overlap = keyed(pd.read_csv(z.open('sales_train_evaluation.csv'),usecols=['item_id','store_id',*overlap_cols]))
    overlap_qty = overlap[overlap_cols].sum(axis=1)
    cal_days = pd.date_range(first,periods=28)
    wm = calendar.loc[cal_days,'wm_yr_wk']
    blocks = []
    for block in pd.read_csv(z.open('sell_prices.csv'),chunksize=500000):
        blocks.append(block.loc[block.wm_yr_wk.isin(wm)])
    prices = pd.concat(blocks,ignore_index=True)
    prices['sku'] = prices.item_id+'@'+prices.store_id
    matrix = prices.pivot(index='sku',columns='wm_yr_wk',values='sell_price').reindex(sales.index)
    results = {}
    for offset in range(0,28,7):
        days = cal_days[offset:offset+7]
        units = sales[[f'd_{1942+offset+j}' for j in range(7)]].to_numpy(dtype=float)
        price = matrix[wm.loc[days].tolist()].to_numpy()
        if not (np.isfinite(units).all() and (units>=0).all() and (units==units.astype(int)).all()):
            raise ValueError('Invalid daily quantity')
        if ((units>0) & ~np.isfinite(price)).any():
            raise ValueError('Sales without price')
        observed = np.isfinite(price).all(axis=1)
        count = np.isfinite(price).sum(axis=1)
        avg = np.divide(np.nansum(price,axis=1),count,out=np.full(len(count),np.nan),where=count>0)
        results[days[0]] = pd.DataFrame(dict(q=units.sum(axis=1),p=avg,observed=observed),index=sales.index)
    return overlap_qty,results


def metrics(sku,params,qhist,previous_price,target,mask,week,period,store):
    last = qhist.iloc[:,-1].to_numpy()
    mean4 = qhist.mean(axis=1,skipna=False).to_numpy()
    st = params.reindex(sku)
    c,b,phi,qm,qs,pm,ps = [st[k].to_numpy() for k in ['c','b','phi','qm','qs','pm','ps']]
    use = np.isfinite(c) & np.isfinite(previous_price) & (previous_price>0)
    est = np.maximum(0,qm+qs*(c+phi*((last-qm)/qs-b*(previous_price-pm)/ps)+b*(previous_price-pm)/ps))
    values = []
    for model,pred in zip(MODELS,[last,mean4,np.where(use,est,last)]):
        err=(pred-target)[mask]
        if not np.isfinite(err).all():
            raise ValueError('Incomplete history on scored keys')
        values.append(dict(period=period,week=week.date().isoformat(),store=store,model=model,
            n=len(err),absolute_error=np.abs(err).sum(),squared_error=err@err,
            fitted_applied=int(use[mask].sum()) if model==MODELS[-1] else 0))
    return values


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--v2-zip',type=Path,required=True)
    p.add_argument('--external-m5',type=Path,required=True)
    a=p.parse_args()
    bundle=ROOT/'final_system/runtime/models'/f"models-{SPEC['bundle_sha256']}.json.gz"
    for path,k in [(a.v2_zip,'v2_sha256'),(a.external_m5,'external_sha256'),(bundle,'bundle_sha256')]:
        if digest(path)!=SPEC[k]:
            raise ValueError(f'Input hash mismatch: {path}')
    with gzip.open(bundle) as f:
        serving=json.load(f)['m5']
    params={}
    for sku,model in serving.items():
        s=model['arimax']
        if s:
            c,b,phi,_=s['params']
            params[sku]=dict(c=c,b=b,phi=phi,qm=s['qty_mean'],qs=s['qty_sd'],pm=s['price_mean'],ps=s['price_sd'])
    params=pd.DataFrame.from_dict(params,orient='index')
    with zipfile.ZipFile(a.external_m5) as z:
        sales_sha = hashlib.sha256(z.read('sales_test_evaluation.csv')).hexdigest()
        if sales_sha != OFFICIAL_SALES:
            raise ValueError('Evaluation sales differ from the organizers’ file')
        overlap,future=get_external(z)
    rows=[]
    with zipfile.ZipFile(a.v2_zip) as z:
        keyname=next(n for n in z.namelist() if n.endswith('test_keys_m5.csv'))
        keys=pd.read_csv(z.open(keyname),parse_dates=['week'])
        assert len(keys)==1220898 and not keys.duplicated(['week','sku']).any()
        old_dates=sorted(keys.week.unique())
        assert len(old_dates)==42 and set(keys.sku)==set(serving)
        for name in sorted(n for n in z.namelist() if '/m5/weekly_' in n):
            store=Path(name).stem.removeprefix('weekly_')
            raw=pd.read_csv(z.open(name),usecols=['week','sku','qty','price','split'],parse_dates=['week'])
            q=raw.pivot(index='sku',columns='week',values='qty').sort_index(axis=1)
            price=raw.pivot(index='sku',columns='week',values='price').reindex_like(q)
            local=keys[keys.sku.str.endswith('@'+store)]
            assert set(local.sku)==set(q.index) and set(local.week)==set(old_dates) and len(local)==42*len(q)
            assert q.columns[-1]==pd.Timestamp('2016-05-16')
            np.testing.assert_array_equal(q.iloc[:,-1],overlap.loc[q.index])
            for i,week in enumerate(old_dates):
                pos=q.columns.get_loc(week)
                rows.extend(metrics(q.index,params,q.iloc[:,pos-4:pos],price.iloc[:,pos-1].to_numpy(),
                    q.iloc[:,pos].to_numpy(),np.ones(len(q),bool),week,'old_first21' if i<21 else 'old_last21',store))
            for week,new in sorted(future.items()):
                assert q.columns[-1].date()+timedelta(days=7)==week.date()
                y=new.loc[q.index]
                rows.extend(metrics(q.index,params,q.iloc[:,-4:],price.iloc[:,-1].to_numpy(),y.q.to_numpy(),
                    y.observed.to_numpy(),week,'external4',store))
                q[week],price[week]=y.q,y.p
    OUT.mkdir(parents=True,exist_ok=True)
    details=pd.DataFrame(rows)
    details.to_csv(OUT/'forecast_by_store_week.csv',index=False)
    totals=details.groupby(['period','model'],sort=False).agg(
        n=('n','sum'),absolute_error=('absolute_error','sum'),squared_error=('squared_error','sum'),
        fit_n=('fitted_applied','sum'),weeks=('week','nunique'),start=('week','min'),end=('week','max')).reset_index()
    totals['mae']=totals.absolute_error/totals.n
    totals['rmse']=np.sqrt(totals.squared_error/totals.n)
    totals.to_csv(OUT/'forecast_summary.csv',index=False)
    provenance=dict(protocol_sha256=digest(PROTOCOL),external_file_sha256=digest(a.external_m5),
        prepared_sha256=digest(a.v2_zip),state_sha256=digest(bundle),roster=len(serving),fit_count=len(params),
        official_sales_sha256=sales_sha,official_pointer=OFFICIAL_POINTER,
        overlap_verified='2016-05-16 week: all old roster IDs and weekly quantities exact',
        future_weeks=[d.date().isoformat() for d in sorted(future)],
        excluded_future_series_weeks=4*len(serving)-int(totals.loc[totals.period.eq('external4'),'n'].iloc[0]))
    (OUT/'forecast_audit.json').write_text(json.dumps(provenance,indent=2)+'\n',encoding='utf-8')
    print(totals[['period','model','n','mae','rmse']].to_string(index=False))


if __name__=='__main__':
    main()
