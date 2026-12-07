from __future__ import annotations
from pathlib import Path
from types import SimpleNamespace
from hashlib import sha256
import json,time,random
import numpy as np
import pandas as pd
import torch
from .data import protocol,feature_arrays,unscale,metrics,write_json,assert_identity


def statistical_predictions(panel,rows,output):
    from final_system.source_training import _fit_sku,predict_quantity
    from final_system.pipeline.estimators import fit_series,ARIMAX
    from final_system.engine import _price_point,InferenceError
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    cache=output/'statistical_models.json'
    states=json.loads(cache.read_text('utf8')) if cache.exists() else {}
    dates=pd.date_range(panel.date.min(),panel.date.max());period={d:i for i,d in enumerate(dates)}
    train_dates=dates[dates<=panel.loc[panel.split.eq('train'),'date'].max()]
    for sku in sorted(rows.sku.unique()):
        if str(sku) in states:continue
        g=panel.loc[panel.sku.eq(sku)&panel.split.eq('train')].sort_values('date')
        ols=_fit_sku(g.rename(columns={'date':'week'}),period)
        history=g.set_index('date').reindex(train_dates)
        state,status=fit_series(history.qty.to_numpy(),history.price.to_numpy(),ARIMAX)
        states[str(sku)]={'ols':ols,'arimax':state,'arimax_status':status}
        write_json(cache,states)
    pd.DataFrame([{'sku':s,'ols_native':v['ols'] is not None,'arimax_native':v['arimax'] is not None,
                   'arimax_status':v['arimax_status']} for s,v in states.items()]).to_csv(output/'native_coverage.csv',index=False)
    mean=rows[[f'qty_lag_{i}' for i in range(1,8)]].mean(axis=1).to_numpy()
    results={}
    for method in ['naive_last','mean_7','ols_fallback','arimax_fallback']:
        prediction=[];native=[]
        for j,row in enumerate(rows.itertuples()):
            value=float(mean[j]);used=True
            if method=='naive_last':value=float(row.qty_lag_1)
            elif method=='ols_fallback':
                state=states[str(row.sku)]['ols'];used=state is not None
                if used:value=predict_quantity({'models':{str(row.sku):state}},str(row.sku),row.price,row.period_index)
            elif method=='arimax_fallback':
                state=states[str(row.sku)]['arimax'];used=state is not None
                if used:
                    try:value=_price_point(state,SimpleNamespace(qty=row.qty_lag_1,price=row.price_lag_1),row.price)['predicted_qty']
                    except InferenceError:used=False;value=float(mean[j])
            prediction.append(value);native.append(used)
        frame=rows[['sku','date','split','qty','price']].copy()
        frame['predicted_qty']=prediction;frame['native_model']=native
        results[method]=frame
    return results


def _arrays(rows,scalers,train_days):
    return feature_arrays(rows,scalers,sorted(scalers),train_days)


def _row_digest(rows):
    return sha256(pd.util.hash_pandas_object(rows,index=False).values.tobytes()).hexdigest()


def xgb_unit(rows,scalers,train_days,seed,depth,trees,output):
    import xgboost as xgb
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    a=_arrays(rows,scalers,train_days)
    x=np.column_stack((a['history'].reshape(len(rows),-1),a['auxiliary'],
                       np.eye(len(scalers),dtype=np.float32)[a['sku']])).astype(np.float32)
    y=np.log1p(rows.qty.to_numpy(dtype=float))
    identity={'seed':seed,'depth':depth,'trees':trees,'rows':_row_digest(rows)}
    meta=output/'complete.json';model=xgb.XGBRegressor(n_estimators=trees,max_depth=depth,learning_rate=.05,
                min_child_weight=3,subsample=.8,colsample_bytree=.9,objective='reg:squarederror',
                tree_method='hist',random_state=seed,n_jobs=4)
    if meta.exists():
        record=json.loads(meta.read_text('utf8'));assert_identity(identity,record['identity'])
        model.load_model(output/'model.ubj')
    else:
        start=time.perf_counter();mask=rows.split.eq('train').to_numpy()
        model.fit(x[mask],y[mask]);pred=np.maximum(0,np.expm1(np.clip(model.predict(x),-30,30)))
        val=rows.split.eq('validation').to_numpy()
        record={'identity':identity,'validation_rmse':metrics(rows.qty.to_numpy()[val],pred[val])['rmse'],
                'training_seconds':time.perf_counter()-start}
        model.save_model(output/'model.ubj');write_json(meta,record)
        print(f'[xgboost] seed={seed} depth={depth} trees={trees} val_RMSE={record["validation_rmse"]:.5f}',flush=True)
    pred=np.maximum(0,np.expm1(np.clip(model.predict(x),-30,30)))
    return {'prediction':pred,**record}


def _save_torch(path,value):
    path=Path(path);temp=path.with_suffix('.tmp');torch.save(value,temp);temp.replace(path)


def neural_unit(rows,scalers,train_days,architecture,seed,lr,output,device='cuda',
                protocol_neural=None,stop_after_epoch=None,output_activation='softplus'):
    from experiments.forecast_torch import SequenceForecaster
    cfg=protocol()['neural'] if protocol_neural is None else protocol_neural
    output=Path(output);output.mkdir(parents=True,exist_ok=True);checkpoint=output/'last.pt'
    identity={'architecture':architecture,'seed':seed,'lr':lr,'settings':cfg,'rows':_row_digest(rows),'scalers':scalers,'device':str(device)}
    # Preserve compatibility with historical Softplus checkpoints.
    if output_activation != 'softplus':identity['output_activation']=output_activation
    torch.set_num_threads(2);torch.manual_seed(seed);random.seed(seed);np.random.seed(seed)
    if str(device).startswith('cuda'):
        torch.cuda.manual_seed_all(seed);torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    model=SequenceForecaster(architecture,7,2,6,hidden_dim=cfg['hidden_dim'],
        transformer_dim=cfg['transformer_dim'],transformer_layers=cfg['transformer_layers'],
        transformer_heads=cfg['transformer_heads'],dropout=cfg['dropout'],sku_count=len(scalers),
        sku_embedding_dim=cfg['sku_embedding_dim'],output_activation=output_activation).to(device)
    optimizer=torch.optim.Adam(model.parameters(),lr=lr)
    a=_arrays(rows,scalers,train_days)
    tensors={k:torch.as_tensor(a[k],device=device) for k in ['history','auxiliary','sku','target']}
    train_idx=torch.as_tensor(np.flatnonzero(rows.split.eq('train')),device='cpu')
    val_idx=torch.as_tensor(np.flatnonzero(rows.split.eq('validation')),device=device)
    generator=torch.Generator().manual_seed(seed)
    history=[];best=None;best_rmse=float('inf');best_epoch=0;stale=0;complete=False
    seconds=0.
    if checkpoint.exists():
        saved=torch.load(checkpoint,map_location=device,weights_only=False);assert_identity(identity,saved['identity'])
        model.load_state_dict(saved['model']);optimizer.load_state_dict(saved['optimizer'])
        history=saved['history'];best=saved['best'];best_rmse=saved['best_rmse'];best_epoch=saved['best_epoch']
        stale=saved['stale'];complete=saved['complete'];seconds=saved['training_seconds']
        generator.set_state(saved['generator'].cpu());torch.set_rng_state(saved['torch_rng'].cpu())
        if saved['cuda_rng'] is not None and str(device).startswith('cuda'):torch.cuda.set_rng_state_all([x.cpu() for x in saved['cuda_rng']])
        print(f'[{architecture}] resumed seed={seed} lr={lr} epoch={len(history)} complete={complete}',flush=True)
    def forward(indices):
        return model(tensors['history'][indices],tensors['auxiliary'][indices],tensors['sku'][indices])
    def save(finished):
        _save_torch(checkpoint,{'identity':identity,'model':model.state_dict(),'optimizer':optimizer.state_dict(),
                'history':history,'best':best,'best_rmse':best_rmse,'best_epoch':best_epoch,'stale':stale,
                'complete':finished,'training_seconds':seconds,'generator':generator.get_state(),
                'torch_rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state_all() if str(device).startswith('cuda') else None})
    if not complete:
        for epoch in range(len(history)+1,cfg['max_epochs']+1):
            started=time.perf_counter();model.train();order=train_idx[torch.randperm(len(train_idx),generator=generator)]
            squared=0.;seen=0
            for part in order.split(cfg['batch_size']):
                indices=part.to(device);optimizer.zero_grad(set_to_none=True)
                output_z=forward(indices);loss=torch.mean((output_z-tensors['target'][indices])**2)
                if not torch.isfinite(loss):raise ValueError('Non-finite neural training loss')
                loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);optimizer.step()
                squared+=float(loss.detach())*len(part);seen+=len(part)
            model.eval()
            with torch.no_grad():
                val_z=torch.cat([forward(part) for part in val_idx.split(1024)]).cpu().numpy()
            val_mask=rows.split.eq('validation').to_numpy()
            val_raw=np.maximum(0,np.expm1(np.clip(val_z*a['qsd'][val_mask]+a['qmean'][val_mask],-30,30)))
            score=metrics(rows.qty.to_numpy()[val_mask],val_raw)['rmse']
            val_mse=float(np.mean((val_z-a['target'][val_mask])**2))
            if score<best_rmse:
                best_rmse=score;best_epoch=epoch;stale=0
                best={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
                _save_torch(output/'best.pt',{'state_dict':best,'identity':identity,'epoch':epoch})
            else:stale+=1
            history.append({'epoch':epoch,'train_mse_z_log':squared/seen,'validation_mse_z_log':val_mse,'validation_rmse_raw':score})
            finished=epoch>=cfg['max_epochs'] or (epoch>=cfg['min_epochs'] and stale>=cfg['patience'])
            seconds+=time.perf_counter()-started;save(finished)
            write_json(output/'history.json',history)
            if epoch==1 or epoch%10==0:print(f'[{architecture}] seed={seed} lr={lr} epoch={epoch} val_RMSE={score:.5f} best={best_epoch}',flush=True)
            if stop_after_epoch is not None and epoch>=stop_after_epoch:raise InterruptedError('test interruption after saved epoch')
            if finished:break
        save(True)
    model.load_state_dict(best);model.eval()
    with torch.no_grad():
        result=torch.cat([forward(part) for part in torch.arange(len(rows),device=device).split(1024)]).cpu().numpy()
    record={'identity':identity,'history':history,'best_epoch':best_epoch,'validation_rmse':best_rmse,
            'epochs':len(history),'training_seconds':seconds,'parameter_count':sum(p.numel() for p in model.parameters())}
    write_json(output/'complete.json',record)
    return {'prediction':unscale(result,a),**record}
