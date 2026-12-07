"""Export the report's Lazada activation ablation as PNG, SVG and PDF.

Run with a Python that already has Matplotlib: python -m experiments.report_revision_charts
No training packages or datasets are modified.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import os
from pathlib import Path
import statistics


ROOT = Path(__file__).resolve().parents[1]
ARTIFACT = ROOT/'experiments/artifacts/lazada_report_ablation_489'
OUTPUT = ROOT/'output/report_revision_support/revision_20261206/figures'
STEM = 'lazada_output_activation_ablation'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rows(path):
    with path.open(encoding='utf8', newline='') as handle:
        return list(csv.DictReader(handle))


def checked_metrics():
    verification = json.loads((ARTIFACT/'verification.json').read_text())
    if not verification['passed'] or verification['test_rows']!=489 or verification['test_skus']!=136:
        raise ValueError('The figure requires the verified original 489-row test cohort')
    summary = [r for r in rows(ARTIFACT/'metrics_summary.csv')
               if r['split']=='test' and r['primary'].lower()=='true']
    detailed = rows(ARTIFACT/'metrics_per_seed.csv')
    if len(summary)!=5:
        raise ValueError('Expected four neural configurations and the zero baseline')
    result = {(r['architecture'],r['activation']):r for r in summary}
    for architecture in ['lstm','transformer']:
        for activation in ['softplus','linear']:
            record = result[architecture,activation]
            units = [r for r in detailed if r['split']=='test' and r['architecture']==architecture
                     and r['activation']==activation and r['cohort']==record['cohort']]
            if len(units)!=5 or {int(r['seed']) for r in units}!={42,123,456,789,1024}:
                raise ValueError('Incomplete seed coverage')
            if any(int(r['n'])!=489 for r in units):
                raise ValueError('Different evaluation cohort')
            for metric in ['mae','rmse']:
                values = [float(r[metric]) for r in units]
                if not math.isclose(statistics.mean(values),float(record[metric+'_mean']),rel_tol=1e-12):
                    raise ValueError('Summary mean does not match individual seeds')
                if not math.isclose(statistics.stdev(values),float(record[metric+'_sample_std']),rel_tol=1e-12):
                    raise ValueError('Summary standard deviation does not match individual seeds')
    return result


def main():
    data = checked_metrics()
    OUTPUT.mkdir(parents=True,exist_ok=True)
    # Keep the existing plotting installation's cache off the nearly-full root partition.
    config = ROOT.parent/'.runtime-cache/matplotlib'
    config.mkdir(parents=True,exist_ok=True)
    os.environ.setdefault('MPLCONFIGDIR',str(config))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from matplotlib.ticker import FuncFormatter, MultipleLocator

    colors = {'softplus':'#356AA0','linear':'#2B8A78'}
    baseline_color = '#A14B36'
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,
        'axes.titlesize':13,'axes.labelsize':11,'axes.edgecolor':'#7E8790',
        'xtick.color':'#303941','ytick.color':'#303941','text.color':'#202B33',
        'pdf.fonttype':42,'svg.fonttype':'path','savefig.facecolor':'white'})
    fig, axes = plt.subplots(1,2,figsize=(11.8,5.7))
    fig.subplots_adjust(left=.075,right=.98,bottom=.13,top=.76,wspace=.26)
    fig.suptitle('Ảnh hưởng của hàm kích hoạt đầu ra trên Lazada',x=.075,y=.965,ha='left',fontsize=16,fontweight='bold')
    legend = [Patch(facecolor=colors['softplus'],label='Softplus'),
              Patch(facecolor=colors['linear'],label='Tuyến tính'),
              Line2D([0],[0],color=baseline_color,linestyle=(0,(5,3)),linewidth=1.6,label='Luôn dự báo 0')]
    fig.legend(handles=legend,loc='upper left',bbox_to_anchor=(.065,.91),ncol=3,frameon=False,
               handlelength=2.1,columnspacing=2.5)
    zero = data['always_zero','zero']
    plotted = []
    for ax,metric,title,limit,spacing in zip(axes,['mae','rmse'],['(a) MAE','(b) RMSE'],[1.35,3.1],[.25,.5]):
        ax.set_title(title,loc='left',fontweight='bold',pad=14)
        ax.set_axisbelow(True)
        ax.grid(axis='y',color='#E4E8EB',linewidth=.8)
        ax.spines[['top','right']].set_visible(False)
        ax.set_ylim(0,limit)
        ax.set_xlim(-.6,1.6)
        ax.yaxis.set_major_locator(MultipleLocator(spacing))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v,_:f'{v:g}'.replace('.',',')))
        ax.set_ylabel('Sai số (sản phẩm/ngày)')
        ax.set_xticks([0,1],['LSTM','Transformer'])
        ax.tick_params(axis='x',length=0,pad=12)
        ax.tick_params(axis='y',length=0,pad=7)
        ax.axhline(float(zero[metric+'_mean']),color=baseline_color,linestyle=(0,(5,3)),linewidth=1.6,zorder=4)
        for activation,offset in [('softplus',-.18),('linear',.18)]:
            for x,architecture in enumerate(['lstm','transformer']):
                record = data[architecture,activation]
                mean,sd = float(record[metric+'_mean']),float(record[metric+'_sample_std'])
                ax.bar(x+offset,mean,width=.3,color=colors[activation],zorder=3)
                ax.errorbar(x+offset,mean,yerr=sd,fmt='none',ecolor='#26343F',elinewidth=1.1,
                            capsize=4,capthick=1.1,zorder=5)
                label_y = mean+sd+limit*.025
                reference_y = float(zero[metric+'_mean'])
                if label_y-limit*.012 <= reference_y <= label_y+limit*.045:
                    label_y = max(label_y,reference_y+limit*.025)
                ax.text(x+offset,label_y,f'{mean:.3f}'.replace('.',','),
                        ha='center',va='bottom',fontsize=10,
                        bbox={'facecolor':'white','edgecolor':'none','pad':.8},zorder=6)
                plotted.append({'metric':metric,'architecture':architecture,'activation':activation,
                                'mean':mean,'sample_std':sd,'n':489,'seeds':5})
    files = {}
    for extension in ['png','svg','pdf']:
        path = OUTPUT/f'{STEM}.{extension}'
        fig.savefig(path,dpi=300)
        files[path.name] = {'sha256':sha(path),'bytes':path.stat().st_size}
    plt.close(fig)
    with (OUTPUT/f'{STEM}_data.csv').open('w',encoding='utf8',newline='') as handle:
        writer = csv.DictWriter(handle,fieldnames=['metric','architecture','activation','mean','sample_std','n','seeds'])
        writer.writeheader();writer.writerows(plotted)
    manifest = {'passed':True,'figure':STEM,'test_rows':489,'test_skus':136,
        'source_metrics':{'path':str(ARTIFACT/'metrics_summary.csv'),'sha256':sha(ARTIFACT/'metrics_summary.csv')},
        'source_individual_seeds_sha256':sha(ARTIFACT/'metrics_per_seed.csv'),
        'individual_seed_mean_and_sample_std_verified':True,
        'baseline':{metric:float(zero[metric+'_mean']) for metric in ['mae','rmse']},
        'error_bars':'sample standard deviation across 5 seeds; not confidence intervals',
        'generator':{'path':str(Path(__file__)),'sha256':sha(Path(__file__))},'files':files}
    (OUTPUT/'figure_manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    print(f'Exported PNG/SVG/PDF to {OUTPUT}; all means/SDs verified against 5 seeds',flush=True)


if __name__ == '__main__':
    main()
