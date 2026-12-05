"""Scientific figures from frozen predictions; no model fitting here."""
from pathlib import Path
import os,json
import numpy as np
import pandas as pd
from .data import digest,write_json

LABEL={'naive_last':'Ngày trước','mean_7':'Trung bình 7 ngày','ols_fallback':'OLS + dự phòng',
       'arimax_fallback':'ARIMAX + dự phòng','xgboost':'XGBoost','lstm':'LSTM','transformer':'Transformer'}
ORDER=list(LABEL)


def charts(output):
    output=Path(output);out=output/'figures';out.mkdir(exist_ok=True)
    cache=output/'matplotlib_cache';cache.mkdir(exist_ok=True);os.environ['MPLCONFIGDIR']=str(cache.resolve())
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,'axes.spines.right':False,
                         'axes.titlesize':13,'axes.labelsize':11,'savefig.facecolor':'white'})
    summary=pd.read_csv(output/'metrics_summary.csv');summary=summary.loc[summary.split.eq('test')].set_index('method').loc[ORDER]
    predictions=pd.concat([pd.read_csv(p,dtype={'sku':str},parse_dates=['date']) for p in sorted((output/'predictions').glob('*.csv'))],ignore_index=True)
    test=predictions.loc[predictions.split.eq('test')].copy();test['error']=test.predicted_qty-test.qty
    panel=pd.read_csv(output/'panel.csv',dtype={'sku':str},parse_dates=['date'])
    manifest=json.loads((output/'manifest.json').read_text('utf8'));audit=manifest['audit'];colors=['#7d8994','#a7b3bd','#be8a39','#197b69','#3268a8','#7e5aa6','#a34e68']
    produced=[]
    def save(fig,name):
        fig.savefig(out/(name+'.png'),dpi=180,bbox_inches='tight');fig.savefig(out/(name+'.svg'),bbox_inches='tight')
        plt.close(fig);produced.extend([out/(name+'.png'),out/(name+'.svg')])
    fig,axes=plt.subplots(1,2,figsize=(13,5.3),layout='constrained')
    y=np.arange(len(ORDER))
    for ax,metric,title in zip(axes,['mae','rmse'],['MAE','RMSE']):
        values=summary[metric+'_mean'].to_numpy();sd=summary[metric+'_sample_std'].fillna(0).to_numpy()
        ax.barh(y,values,color=colors,xerr=sd,capsize=3)
        ax.set_yticks(y,[LABEL[m] for m in ORDER]);ax.invert_yaxis();ax.set_xlabel('Sản phẩm mỗi ngày — thấp hơn tốt hơn');ax.set_title(title)
        ax.grid(axis='x',alpha=.2);ax.set_axisbelow(True)
        for i,v in enumerate(values):ax.text(v+sd[i]+max(values)*.015,i,f'{v:.3f}',va='center',fontsize=9)
        ax.set_xlim(0,max(values+sd)*1.22)
    fig.suptitle(f'Lazada theo ngày · {len(test.loc[test.method.eq("mean_7")])} quan sát kiểm thử chung\nThanh sai số: độ lệch chuẩn giữa 5 seed; phương pháp xác định chỉ có một kết quả',fontsize=12)
    save(fig,'01_mae_rmse_comparison')
    fig,axes=plt.subplots(1,2,figsize=(13,5),layout='constrained')
    box=[]
    for method in ORDER:
        part=test.loc[test.method.eq(method)];seed=-1 if -1 in part.seed.values else 42
        box.append(np.log1p(np.abs(part.loc[part.seed.eq(seed),'error'])))
    axes[0].boxplot(box,vert=False,tick_labels=[LABEL[m] for m in ORDER],showfliers=True)
    axes[0].set_xlabel('log(1 + sai số tuyệt đối)');axes[0].set_title('Phân bố lỗi — mô hình ngẫu nhiên dùng seed 42')
    axes[0].invert_yaxis()
    for method,color in zip(ORDER,colors):
        part=test.loc[test.method.eq(method)];seed=-1 if -1 in part.seed.values else 42
        err=np.sort(np.abs(part.loc[part.seed.eq(seed),'error']))
        axes[1].plot(err,np.arange(1,len(err)+1)/len(err),label=LABEL[method],color=color)
    axes[1].set_xscale('symlog',linthresh=1);axes[1].set_xlabel('Sai số tuyệt đối (sản phẩm/ngày)');axes[1].set_ylabel('Tỷ lệ quan sát tích lũy')
    axes[1].set_title('Tỷ lệ dự báo theo mức sai số');axes[1].legend(fontsize=9)
    save(fig,'02_error_distributions')
    # Example selection is made on training volume, not by looking for a test win.
    tested=set(test.sku)
    selected=panel.loc[panel.split.eq('train')&panel.sku.isin(tested)].groupby('sku').qty.sum().sort_values(ascending=False).head(3).index
    fig,axes=plt.subplots(len(selected),1,figsize=(12,3.3*len(selected)),squeeze=False,layout='constrained')
    for ax,sku in zip(axes[:,0],selected):
        actual=panel.loc[panel.sku.eq(sku)].set_index('date').reindex(pd.date_range(panel.date.min(),panel.date.max())).rename_axis('date').reset_index()
        ax.plot(actual.date,actual.qty,'o-',color='#25333d',label='Quan sát gốc',markersize=3)
        for method in ['mean_7','arimax_fallback','xgboost','lstm','transformer']:
            part=test.loc[test.sku.eq(sku)&test.method.eq(method)&test.seed.eq(-1 if method in ['mean_7','arimax_fallback'] else 42)].sort_values('date')
            ax.plot(part.date,part.predicted_qty,'o--',label=LABEL[method],markersize=3)
        ax.axvline(pd.Timestamp(audit['test_start']),color='gray',linestyle=':');ax.set_title(f'SKU {sku} — chọn theo lượng bán huấn luyện');ax.set_ylabel('Sản phẩm/ngày');ax.grid(alpha=.15)
    axes[0,0].legend(ncol=3,fontsize=9)
    save(fig,'03_observed_vs_predicted')
    fig,axes=plt.subplots(2,2,figsize=(12,8),layout='constrained')
    for row,method in enumerate(['lstm','transformer']):
        selection=json.loads((output/f'{method}_selection.json').read_text('utf8'));lr=selection['learning_rate']
        for seed in [42,123,456,789,1024]:
            h=pd.read_json(output/method/f'seed_{seed}_lr_{lr:g}'/'history.json')
            axes[row,0].plot(h.epoch,h.train_mse_z_log,label=f'Train {seed}',alpha=.8)
            if seed==42:axes[row,0].plot(h.epoch,h.validation_mse_z_log,'k--',label='Validation 42')
            axes[row,1].plot(h.epoch,h.validation_rmse_raw,label=str(seed))
        axes[row,0].set_title(f'{LABEL[method]} — mất mát trên lượng bán log đã chuẩn hóa');axes[row,0].set_ylabel('MSE');axes[row,0].set_yscale('log')
        axes[row,1].set_title(f'{LABEL[method]} — RMSE xác thực trên lượng bán gốc');axes[row,1].set_ylabel('Sản phẩm/ngày')
        for ax in axes[row]:ax.set_xlabel('Epoch');ax.legend(fontsize=8);ax.grid(alpha=.15)
    save(fig,'04_learning_curves')
    fig,axes=plt.subplots(1,3,figsize=(15,4.7),layout='constrained')
    axes[0].hist(np.log1p(panel.qty),bins=30,color='#197b69');axes[0].set_xlabel('log(1 + lượng bán)');axes[0].set_ylabel('Số bản ghi');axes[0].set_title('Phân bố lượng bán ngày')
    axes[1].hist(np.log10(panel.price),bins=25,color='#3268a8');axes[1].set_xlabel('log10(giá VNĐ)');axes[1].set_title('Phân bố giá')
    counts=panel.groupby('date').size().reindex(pd.date_range(panel.date.min(),panel.date.max()),fill_value=0)
    axes[2].plot(counts.index,counts.values,'o-',markersize=3,color='#25333d');axes[2].set_ylabel('Số sản phẩm có quan sát');axes[2].tick_params(axis='x',rotation=35);axes[2].set_title('Độ phủ dữ liệu theo ngày')
    for cut,label,color in [(audit['validation_start'],'Bắt đầu xác thực','#c58c26'),(audit['test_start'],'Bắt đầu kiểm thử','#a34e68')]:
        axes[2].axvline(pd.Timestamp(cut),linestyle='--',label=label,color=color)
    axes[2].legend(fontsize=8)
    save(fig,'05_data_histograms_and_coverage')
    by_sku=pd.read_csv(output/'metrics_per_sku.csv',dtype={'sku':str});by_sku=by_sku.loc[by_sku.split.eq('test')]
    fig,ax=plt.subplots(figsize=(10,5.7),layout='constrained')
    per_method=[]
    for method in ORDER:
        per_method.append(by_sku.loc[by_sku.method.eq(method)].groupby('sku').mae.mean().to_numpy())
    ax.boxplot([np.log1p(x) for x in per_method],vert=False,tick_labels=[LABEL[m] for m in ORDER]);ax.invert_yaxis()
    ax.set_xlabel('log(1 + MAE mỗi sản phẩm)');ax.set_title('Sai số theo sản phẩm — lấy trung bình seed cho mô hình ngẫu nhiên')
    save(fig,'06_per_sku_errors')
    write_json(output/'charts_manifest.json',{'chart_code_sha256':digest(__file__),
            'figures':{str(p.relative_to(output)):digest(p) for p in produced},
            'example_skus_selected_by_train_volume':[str(x) for x in selected]})
    print(f'[charts] saved {len(produced)//2} PNG/SVG pairs to {out}',flush=True)
