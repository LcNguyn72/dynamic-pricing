from __future__ import annotations
from pathlib import Path
from hashlib import sha256
import json
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[2]

DEFAULT_OUTPUT=ROOT/'experiments/artifacts/lazada_daily_v2'
DEFAULT_SOURCE=ROOT/'data/reproduction/training_archive/experiments/artifacts/lazada_daily_v2/input_daily.csv'


def protocol():
    return json.loads(Path(__file__).with_name('protocol.json').read_text('utf8'))


def digest(path):return sha256(Path(path).read_bytes()).hexdigest()


def write_json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf8')
    temp.replace(path)


def assert_identity(expected,actual):
    if expected!=actual:raise ValueError('Input/config/source identity changed; use a new output folder')


def clean_daily(source):
    d=source.copy();d.columns=d.columns.astype(str).str.strip()
    d['sku']=d['id'].astype('string').str.strip()
    d['timestamp']=pd.to_datetime(d['crawl_date'],errors='coerce')
    d['qty']=pd.to_numeric(d['daily_sold'],errors='coerce')
    d['price']=pd.to_numeric(d['price'],errors='coerce')
    d=d.dropna(subset=['sku','timestamp','qty','price'])
    d=d.loc[d.sku.ne('')&np.isfinite(d.qty)&np.isfinite(d.price)&d.qty.ge(0)&d.price.gt(0)]
    d['date']=d.timestamp.dt.normalize()
    d=d.sort_values('timestamp',kind='stable').drop_duplicates(['sku','date'],keep='last')
    if d.empty:raise ValueError('No valid daily observations')
    return d[['sku','date','qty','price']].sort_values(['sku','date']).reset_index(drop=True)


def prepare_frames(panel,settings=None):
    settings=protocol() if settings is None else settings
    panel=panel.copy();panel['date']=pd.to_datetime(panel.date)
    if panel.duplicated(['sku','date']).any():raise ValueError('Duplicate SKU/date')
    dates=pd.date_range(panel.date.min(),panel.date.max(),freq='D')
    n=len(dates);a=int(n*settings['train_fraction']);b=int(n*settings['train_validation_fraction'])
    lookback=settings['lookback_days']
    if a<=lookback or b<=a or b>=n:raise ValueError('Insufficient calendar history')
    split=pd.Series(['train']*a+['validation']*(b-a)+['test']*(n-b),index=dates)
    panel['split']=panel.date.map(split)
    frames=[];scalers={};eligibility=[]
    for sku,g in panel.groupby('sku',sort=True):
        history=g.set_index('date').reindex(dates)
        train=g.loc[g.split.eq('train')]
        for lag in range(1,lookback+1):
            history[f'qty_lag_{lag}']=history.qty.shift(lag)
            history[f'price_lag_{lag}']=history.price.shift(lag)
        lagcols=[f'{col}_lag_{lag}' for col in ['qty','price'] for lag in range(1,lookback+1)]
        valid=history[['qty','price',*lagcols]].notna().all(axis=1)
        has_train=bool((valid&split.eq('train')).any())
        eligible=len(train)>=settings['min_train_observations'] and has_train
        eligibility.append({'sku':str(sku),'train_observations':len(train),'eligible':eligible,
                            'reason':'eligible' if eligible else 'insufficient_train_history',
                            'valid_test_targets':int(g.split.eq('test').sum()),
                            'complete_test_windows':int((valid&split.eq('test')).sum())})
        if not eligible:continue
        state={}
        for col in ['qty','price']:
            v=np.log1p(train[col].to_numpy()) if col=='qty' else np.log(train[col].to_numpy())
            state[col+'_mean']=float(v.mean());sd=float(v.std(ddof=0));state[col+'_sd']=sd if sd>1e-8 else 1.
        scalers[str(sku)]=state
        result=history.loc[valid,['qty','price',*lagcols]].copy()
        result['sku']=str(sku);result['date']=result.index;result['split']=result.index.map(split)
        result['period_index']=(result.index-dates[0]).days
        frames.append(result.reset_index(drop=True))
    if not frames:raise ValueError('No SKU has enough training windows')
    rows=pd.concat(frames,ignore_index=True).sort_values(['date','sku']).reset_index(drop=True)
    counts=rows.groupby('split').size().to_dict()
    if any(counts.get(s,0)==0 for s in ['train','validation','test']):raise ValueError('Empty split after history filtering')
    audit={'calendar_start':str(dates[0].date()),'calendar_end':str(dates[-1].date()),'calendar_days':n,
           'observed_dates':panel.date.nunique(),'split_day_counts':{'train':a,'validation':b-a,'test':n-b},
           'train_end':str(dates[a-1].date()),'validation_start':str(dates[a].date()),
           'validation_end':str(dates[b-1].date()),'test_start':str(dates[b].date()),
           'panel_rows':len(panel),'source_skus':panel.sku.nunique(),'eligible_skus':len(scalers),
           'window_rows':{k:int(v) for k,v in counts.items()},'eligibility':eligibility,
           'missing_calendar_dates':[str(x.date()) for x in dates.difference(pd.DatetimeIndex(panel.date.unique()))]}
    return panel,rows,scalers,audit


def feature_arrays(rows,scalers,skus,train_days):
    settings=protocol();lookback=settings['lookback_days']
    qmean=np.array([scalers[str(s)]['qty_mean'] for s in rows.sku]);qsd=np.array([scalers[str(s)]['qty_sd'] for s in rows.sku])
    pmean=np.array([scalers[str(s)]['price_mean'] for s in rows.sku]);psd=np.array([scalers[str(s)]['price_sd'] for s in rows.sku])
    h=np.stack([np.column_stack(((np.log1p(rows[f'qty_lag_{l}'])-qmean)/qsd,
                                (np.log(rows[f'price_lag_{l}'])-pmean)/psd))
                for l in range(lookback,0,-1)],axis=1).astype(np.float32)
    dates=pd.to_datetime(rows.date);weekday=dates.dt.dayofweek.to_numpy();month=dates.dt.month.to_numpy()
    auxiliary=np.column_stack(((np.log(rows.price)-pmean)/psd,np.sin(2*np.pi*weekday/7),np.cos(2*np.pi*weekday/7),
                              np.sin(2*np.pi*month/12),np.cos(2*np.pi*month/12),rows.period_index/max(train_days-1,1))).astype(np.float32)
    indices=np.array([skus.index(str(s)) for s in rows.sku],dtype=np.int64)
    target=((np.log1p(rows.qty)-qmean)/qsd).to_numpy(dtype=np.float32)
    return {'history':h,'auxiliary':auxiliary,'sku':indices,'target':target,'qmean':qmean,'qsd':qsd}


def unscale(pred,arrays):
    return np.maximum(0,np.expm1(np.clip(np.asarray(pred)*arrays['qsd']+arrays['qmean'],-30,30)))


def metrics(actual,predicted):
    y=np.asarray(actual,dtype=float);p=np.asarray(predicted,dtype=float)
    if len(y)==0 or y.shape!=p.shape or not np.isfinite(y).all() or not np.isfinite(p).all() or (p<0).any():raise ValueError('Invalid score arrays')
    error=p-y;absolute=np.abs(error);den=np.square(y-y.mean()).sum();positive=y>0
    return {'n':len(y),'mae':float(absolute.mean()),'rmse':float(np.sqrt(np.mean(error**2))),
            'wape_pct':float(100*absolute.sum()/y.sum()) if y.sum()>0 else None,
            'r2':float(1-np.square(error).sum()/den) if den>0 else None,
            'mae_log1p':float(np.abs(np.log1p(p)-np.log1p(y)).mean()),'bias':float(error.mean()),
            'mape_positive_pct':float((absolute[positive]/y[positive]).mean()*100) if positive.any() else None,
            'positive_n':int(positive.sum())}


def freeze(output,source=DEFAULT_SOURCE):
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    files=[*Path(__file__).parent.glob('*.py'),Path(__file__).with_name('protocol.json'),
           ROOT/'experiments/forecast_torch.py',ROOT/'final_system/pipeline/estimators.py',
           ROOT/'final_system/source_training.py',ROOT/'final_system/engine.py']
    files=[p for p in files if p.name!='charts.py']
    identity={'daily_sha256':digest(source),'protocol':protocol(),
              'source_hashes':{str(p.relative_to(ROOT)):digest(p) for p in sorted(files)}}
    manifest=output/'manifest.json'
    if manifest.exists():
        saved=json.loads(manifest.read_text('utf8'));assert_identity(saved['identity'],identity)
        for name,expected in saved['data_hashes'].items():
            if digest(output/name)!=expected:raise ValueError(f'Frozen data modified: {name}')
    else:
        snapshot=output/'input_daily.csv';snapshot.write_bytes(Path(source).read_bytes())
        if digest(snapshot)!=identity['daily_sha256']:raise ValueError('Source changed while freezing')
        raw=pd.read_csv(snapshot,dtype={'id':str},encoding='utf-8-sig')
        panel,rows,scalers,audit=prepare_frames(clean_daily(raw))
        panel.to_csv(output/'panel.csv',index=False);rows.to_csv(output/'windows.csv',index=False)
        write_json(output/'scalers.json',scalers);pd.DataFrame(audit.pop('eligibility')).to_csv(output/'sku_eligibility.csv',index=False)
        for p in files:
            dest=output/'source_snapshot'/p.relative_to(ROOT);dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(p.read_bytes())
        import importlib.metadata as meta,platform
        saved={'identity':identity,'audit':audit,'raw_rows':len(raw),'cleaned_rows':len(panel),
               'environment':{'python':platform.python_version(),'packages':{x:meta.version(x) for x in ['numpy','pandas','torch','xgboost','statsmodels','matplotlib']}},
               'data_hashes':{name:digest(output/name) for name in ['input_daily.csv','panel.csv','windows.csv','scalers.json','sku_eligibility.csv']}}
        write_json(manifest,saved)
    panel=pd.read_csv(output/'panel.csv',dtype={'sku':str},parse_dates=['date'])
    rows=pd.read_csv(output/'windows.csv',dtype={'sku':str},parse_dates=['date'])
    scalers=json.loads((output/'scalers.json').read_text('utf8'))
    return panel,rows,scalers,saved
