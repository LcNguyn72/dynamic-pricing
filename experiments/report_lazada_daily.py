"""Readable report figures from the completed daily Lazada benchmark only."""
from pathlib import Path
import os,json
ROOT=Path(__file__).resolve().parents[1]
RUN=ROOT/'experiments/artifacts/lazada_daily_v2'
OUT=ROOT/'output/report_revision_support/lazada_word'
OUT.mkdir(parents=True,exist_ok=True)
os.environ.setdefault('MPLCONFIGDIR',str(OUT/'mpl_cache'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd

ORDER=['naive_last','mean_7','ols_fallback','arimax_fallback','xgboost','lstm','transformer']
LABEL=['Ngày trước','Trung bình 7 ngày','OLS + dự phòng','ARIMAX + dự phòng','XGBoost','LSTM','Transformer']
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':12.5,'axes.spines.top':False,
                    'axes.spines.right':False,'axes.titleweight':'bold','svg.fonttype':'none'})


def save(fig,name):
    fig.savefig(OUT/(name+'.png'),dpi=240,bbox_inches='tight',facecolor='white')
    fig.savefig(OUT/(name+'.svg'),bbox_inches='tight',facecolor='white')
    plt.close(fig)


def data_figure():
    panel=pd.read_csv(RUN/'panel.csv',parse_dates=['date'])
    coverage=pd.read_csv(RUN/'daily_coverage.csv',parse_dates=['date'])
    fig=plt.figure(figsize=(8.3,7.5),layout='constrained')
    grid=fig.add_gridspec(2,2,height_ratios=[1,1.12])
    a=fig.add_subplot(grid[0,0]);b=fig.add_subplot(grid[0,1]);c=fig.add_subplot(grid[1,:])
    a.hist(np.log1p(panel.qty),bins=30,color='#287d73')
    a.set_yscale('log')
    a.set_xlabel('log(1 + lượng bán ngày)');a.set_ylabel('Số quan sát (thang log)');a.set_title('a  Phân bố lượng bán')
    a.text(.95,.92,f'n = {len(panel):,}\nBằng 0: {panel.qty.eq(0).mean():.2%}',transform=a.transAxes,ha='right',va='top',fontsize=10.5)
    b.hist(np.log10(panel.price),bins=25,color='#335f7d')
    b.set_xlabel('log₁₀(giá VNĐ)');b.set_ylabel('Số quan sát');b.set_title('b  Phân bố giá')
    c.plot(coverage.date,coverage.observed_skus,'o-',label='SKU có quan sát',color='#335f7d',ms=3)
    c.plot(coverage.date,coverage.eligible_windows,'s--',label='Cửa sổ đủ lịch sử 7 ngày',color='#287d73',ms=3)
    for cut,color in [('2026-11-10','#bd6936'),('2026-11-16','#8c4d6e')]:c.axvline(pd.Timestamp(cut),color=color,ls=':',lw=1.5)
    c.set_title('c  Độ phủ theo ngày và mốc chia tập');c.set_ylabel('Số SKU / cửa sổ')
    c.xaxis.set_major_locator(mdates.DayLocator(interval=7));c.xaxis.set_major_formatter(mdates.DateFormatter('%d/%m'))
    c.set_xlabel('Ngày năm 2026; vạch dọc: bắt đầu validation và test')
    c.legend(fontsize=10.5,loc='lower left');c.grid(alpha=.18)
    save(fig,'lazada_daily_data')


def comparison():
    table=pd.read_csv(RUN/'metrics_summary.csv');table=table.loc[table.split.eq('test')].set_index('method').loc[ORDER]
    zero=json.loads((RUN/'sanity_zero_baseline.json').read_text())
    fig,axes=plt.subplots(2,1,figsize=(8.4,8.5),layout='constrained')
    labels=LABEL+['Luôn 0 †'];colors=['#8495a0']*2+['#8caeaa']*2+['#335f7d','#8c6e9b','#287d73','#d7dce0']
    for ax,metric in zip(axes,['mae','rmse']):
        val=np.r_[table[metric+'_mean'].to_numpy(),zero[metric]]
        sd=np.r_[table[metric+'_sample_std'].fillna(0).to_numpy(),0]
        y=np.arange(8);ax.barh(y,val,xerr=sd,color=colors,capsize=3,edgecolor='white')
        ax.set_yticks(y,labels);ax.invert_yaxis();ax.set_title(metric.upper())
        ax.set_xlabel('Sản phẩm / ngày — thấp hơn tốt hơn');ax.grid(axis='x',alpha=.15);ax.set_axisbelow(True)
        for i,v in enumerate(val):ax.text(v+sd[i]+max(val)*.025,i,f'{v:.3f}',va='center',fontsize=10.5)
        ax.set_xlim(0,max(val+sd)*1.22)
    fig.suptitle('Lazada theo ngày · cùng 489 quan sát kiểm thử',fontsize=14)
    save(fig,'lazada_daily_comparison')


def learning():
    fig,axes=plt.subplots(2,2,figsize=(9,8),layout='constrained')
    seeds=[42,123,456,789,1024];colors=['#335f7d','#bd6936','#287d73','#8c4d6e','#7d8591']
    for row,method in enumerate(['lstm','transformer']):
        lr=json.loads((RUN/f'{method}_selection.json').read_text())['learning_rate']
        for seed,color in zip(seeds,colors):
            h=pd.DataFrame(json.loads((RUN/method/f'seed_{seed}_lr_{lr:g}'/'history.json').read_text()))
            axes[row,1].plot(h.epoch,h.validation_rmse_raw,color=color,label=f'{seed}',lw=1.5)
            if seed==42:
                axes[row,0].plot(h.epoch,h.train_mse_z_log,color='#335f7d',label='Train 42')
                axes[row,0].plot(h.epoch,h.validation_mse_z_log,color='#bd6936',ls='--',label='Validation 42')
                best=h.loc[h.validation_rmse_raw.idxmin()]
                axes[row,1].scatter([best.epoch],[best.validation_rmse_raw],color=color,s=35,zorder=4)
        for ax in axes[row]:ax.set_xlabel('Epoch');ax.xaxis.set_major_locator(MaxNLocator(integer=True));ax.grid(alpha=.16)
        axes[row,0].set_title(method.upper()+' · MSE trên z-log',fontsize=12.5)
        axes[row,0].set_ylabel('MSE; trục log');axes[row,0].set_yscale('log');axes[row,0].legend(fontsize=10)
        axes[row,1].set_title(method.upper()+' · RMSE validation',fontsize=12.5)
        axes[row,1].set_ylabel('Sản phẩm / ngày')
    handles,labels=axes[0,1].get_legend_handles_labels()
    fig.legend(handles,labels,title='Seed của các đường RMSE',loc='outside lower center',ncol=5,fontsize=10.5)
    save(fig,'lazada_daily_learning')


if __name__=='__main__':
    data_figure();comparison();learning();print(OUT)
