from __future__ import annotations
import argparse,json,os
from pathlib import Path
from contextlib import contextmanager
import numpy as np
import pandas as pd
from .data import DEFAULT_OUTPUT,DEFAULT_SOURCE,freeze,protocol,write_json,metrics,digest


@contextmanager
def run_lock(output):
    path=Path(output);path.mkdir(parents=True,exist_ok=True)
    handle=(path/'.run.lock').open('a+b');handle.seek(0)
    if os.name=='nt':
        import msvcrt
        if handle.read(1)==b'':handle.write(b'0');handle.flush()
        handle.seek(0)
        try:msvcrt.locking(handle.fileno(),msvcrt.LK_NBLCK,1)
        except OSError:handle.close();raise RuntimeError('Another process is using this output directory')
    else:
        import fcntl
        fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
    try:yield
    finally:handle.close()


def export_prediction(output,rows,method,seed,prediction,native=True):
    out=Path(output)/'predictions';out.mkdir(exist_ok=True)
    frame=rows[['sku','date','split','qty','price']].copy()
    frame['predicted_qty']=np.asarray(prediction);frame['native_model']=native
    frame['method']=method;frame['seed']=seed
    frame=frame.loc[frame.split.isin(['validation','test'])]
    if not np.isfinite(frame.predicted_qty).all() or frame.predicted_qty.lt(0).any():raise ValueError('Invalid predictions')
    dest=out/f'{method}_seed_{seed}.csv';temp=dest.with_suffix('.tmp')
    frame.to_csv(temp,index=False);temp.replace(dest)


def train(output,panel,rows,scalers,manifest,device):
    from .models import statistical_predictions,xgb_unit,neural_unit
    cfg=protocol();output=Path(output);train_days=manifest['audit']['split_day_counts']['train']
    for method,frame in statistical_predictions(panel,rows,output/'statistics').items():
        export_prediction(output,rows,method,-1,frame.predicted_qty,frame.native_model)
    print('[statistics] saved baselines, per-SKU OLS/ARIMAX and explicit fallback coverage',flush=True)
    selection_path=output/'xgboost_selection.json'
    if selection_path.exists():selection=json.loads(selection_path.read_text('utf8'))
    else:
        trials=[]
        for depth in cfg['xgboost']['depths']:
            for trees in cfg['xgboost']['trees']:
                result=xgb_unit(rows,scalers,train_days,42,depth,trees,output/'xgboost'/f'seed_42_depth_{depth}_trees_{trees}')
                trials.append({'depth':depth,'trees':trees,'validation_rmse':result['validation_rmse']})
        selection=min(trials,key=lambda v:v['validation_rmse']);selection={**selection,'trials':trials,'selection_seed':42}
        write_json(selection_path,selection)
    for seed in cfg['seeds']:
        depth,trees=selection['depth'],selection['trees']
        result=xgb_unit(rows,scalers,train_days,seed,depth,trees,output/'xgboost'/f'seed_{seed}_depth_{depth}_trees_{trees}')
        export_prediction(output,rows,'xgboost',seed,result['prediction'])
    for architecture in ['lstm','transformer']:
        selection_path=output/f'{architecture}_selection.json'
        if selection_path.exists():selection=json.loads(selection_path.read_text('utf8'))
        else:
            trials=[]
            for lr in cfg['neural']['learning_rates']:
                result=neural_unit(rows,scalers,train_days,architecture,42,lr,
                                   output/architecture/f'seed_42_lr_{lr:g}',device)
                trials.append({'learning_rate':lr,'validation_rmse':result['validation_rmse'],'best_epoch':result['best_epoch']})
            selection={**min(trials,key=lambda v:v['validation_rmse']),'trials':trials,'selection_seed':42}
            write_json(selection_path,selection)
        for seed in cfg['seeds']:
            lr=selection['learning_rate']
            result=neural_unit(rows,scalers,train_days,architecture,seed,lr,
                               output/architecture/f'seed_{seed}_lr_{lr:g}',device)
            export_prediction(output,rows,architecture,seed,result['prediction'])
    print('[train] completed seven method families',flush=True)


def summarize(output):
    output=Path(output)
    frames=[pd.read_csv(p,dtype={'sku':str},parse_dates=['date']) for p in sorted((output/'predictions').glob('*.csv'))]
    all_pred=pd.concat(frames,ignore_index=True)
    scores=[];per_sku=[]
    for (method,seed,split),g in all_pred.groupby(['method','seed','split']):
        scores.append({'method':method,'seed':int(seed),'split':split,
                       'native_fraction':float(g.native_model.mean()),**metrics(g.qty,g.predicted_qty)})
        for sku,part in g.groupby('sku'):
            per_sku.append({'method':method,'seed':int(seed),'split':split,'sku':str(sku),**metrics(part.qty,part.predicted_qty)})
    score=pd.DataFrame(scores);sku_scores=pd.DataFrame(per_sku)
    score.to_csv(output/'metrics_per_seed.csv',index=False);sku_scores.to_csv(output/'metrics_per_sku.csv',index=False)
    summary=[]
    columns=['mae','rmse','wape_pct','r2','mae_log1p','bias','mape_positive_pct']
    for (method,split),g in score.groupby(['method','split']):
        row={'method':method,'split':split,'runs':len(g),'test_rows':int(g.n.iloc[0]),'native_fraction':float(g.native_fraction.mean())}
        for col in columns:
            row[col+'_mean']=float(g[col].mean()) if g[col].notna().any() else None
            row[col+'_sample_std']=float(g[col].std(ddof=1)) if len(g)>1 and g[col].notna().all() else None
        ss=sku_scores.loc[sku_scores.method.eq(method)&sku_scores.split.eq(split)]
        row['macro_sku_mae']=float(ss.groupby('seed').mae.mean().mean());summary.append(row)
    pd.DataFrame(summary).to_csv(output/'metrics_summary.csv',index=False)
    # Secondary comparison on exactly the same native OLS-and-ARIMAX subset.
    test=all_pred.loc[all_pred.split.eq('test')]
    native=test.loc[test.method.isin(['ols_fallback','arimax_fallback'])&test.native_model]
    keysets=[set(zip(g.sku,g.date)) for _,g in native.groupby('method')]
    common=set.intersection(*keysets) if len(keysets)==2 else set()
    subset=[]
    if common:
        selected=test.loc[[key in common for key in zip(test.sku,test.date)]]
        for (method,seed),g in selected.groupby(['method','seed']):
            subset.append({'method':method,'seed':int(seed),'skus':g.sku.nunique(),**metrics(g.qty,g.predicted_qty)})
    pd.DataFrame(subset,columns=['method','seed','skus','n',*columns]).to_csv(output/'metrics_native_common.csv',index=False)
    return score,all_pred


def verify(output,rows,manifest):
    output=Path(output);scores,pred=summarize(output)
    expected=rows.loc[rows.split.eq('test')].copy()
    expected_keys=set(zip(expected.sku,expected.date))
    cfg=protocol();required={m:{-1} for m in ['naive_last','mean_7','ols_fallback','arimax_fallback']}
    required.update({m:set(cfg['seeds']) for m in ['xgboost','lstm','transformer']})
    if set(pred.method)!=set(required):raise ValueError('Incomplete method coverage')
    for method,seeds in required.items():
        frame=pred.loc[pred.method.eq(method)]
        if set(frame.seed)!=seeds:raise ValueError('Incomplete seed coverage')
        for seed in seeds:
            for split in ['validation','test']:
                g=frame.loc[frame.seed.eq(seed)&frame.split.eq(split)]
                ref=rows.loc[rows.split.eq(split),['sku','date','qty','price']]
                if g.duplicated(['sku','date']).any() or set(zip(g.sku,g.date))!=set(zip(ref.sku,ref.date)):raise ValueError('Different evaluation keys')
                join=g.merge(ref,on=['sku','date'],validate='one_to_one',suffixes=('_pred','_raw'))
                for c in ['qty','price']:
                    if not np.allclose(join[c+'_pred'],join[c+'_raw'],rtol=1e-12,atol=0):raise ValueError('Changed raw test labels or price')
                actual=metrics(g.qty,g.predicted_qty)
                record=scores.loc[scores.method.eq(method)&scores.seed.eq(seed)&scores.split.eq(split)].iloc[0]
                if not np.isclose(record['rmse'],actual['rmse']):raise ValueError('Score mismatch')
    for name,value in manifest['data_hashes'].items():
        if digest(output/name)!=value:raise ValueError('Frozen dataset hash mismatch')
    result={'complete':True,'method_families':len(required),'method_seed_units':sum(map(len,required.values())),
            'common_test_rows':len(expected_keys),'common_test_skus':expected.sku.nunique(),
            'raw_labels_preserved':True,'test_labels_capped':False,'all_methods_same_keys':True,
            'predictions_hashes':{str(p.relative_to(output)):digest(p) for p in sorted((output/'predictions').glob('*.csv'))},
            'scope':'one-day-ahead conditional on observed target price; short previously inspected source, exploratory'}
    write_json(output/'verification.json',result)
    print(json.dumps({k:v for k,v in result.items() if k!='predictions_hashes'},ensure_ascii=False),flush=True)
    return result


def main():
    parser=argparse.ArgumentParser(description='Daily Lazada model comparison with checkpoint resumption')
    parser.add_argument('--output',type=Path,default=DEFAULT_OUTPUT);parser.add_argument('--source',type=Path,default=DEFAULT_SOURCE)
    parser.add_argument('--stage',choices=['all','prepare','train','charts','verify'],default='all')
    parser.add_argument('--device',choices=['auto','cpu','cuda'],default='auto');args=parser.parse_args()
    with run_lock(args.output):
        panel,rows,scalers,manifest=freeze(args.output,args.source)
        print('[data] '+json.dumps(manifest['audit'],ensure_ascii=False),flush=True)
        if args.stage in ['all','train']:
            import torch
            device='cuda' if args.device=='auto' and torch.cuda.is_available() else ('cpu' if args.device=='auto' else args.device)
            print(f'[device] {device}',flush=True);train(args.output,panel,rows,scalers,manifest,device)
        if args.stage in ['all','verify','charts']:
            verify(args.output,rows,manifest)
            from .analysis import analyze
            analyze(args.output)
        if args.stage in ['all','charts']:
            from .charts import charts
            charts(args.output)


if __name__=='__main__':main()
