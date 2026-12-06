"""Validate paired runs and aggregate budget results.
python -m experiments.ppo_budget_summary --coverage-only can run before PPO.
"""
import argparse
import json
import math
from importlib.metadata import version
from pathlib import Path
import platform

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from experiments.comparison_v3.common import ROOT, digest

OUT=ROOT/'experiments/report/test_reuse_ppo_budget'
PROTOCOL=Path(__file__).with_name('test_reuse_ppo_protocol.json')
EXTENSION=Path(__file__).with_name('ppo_budget_extension.json')
cfg=json.loads(PROTOCOL.read_text(encoding='utf8'))['ppo']
budgets=cfg['checkpoints']+json.loads(EXTENSION.read_text(encoding='utf8'))['additional_checkpoints']


def coverage():
    rows=[]
    for n in [18055,100]:
        for b in [2048,8192,32768,200192,500000]:
            episodes=math.ceil(b/20)
            expected=-n*math.expm1(episodes*math.log1p(-1/n))
            rng=np.random.default_rng(np.random.SeedSequence([20261205,n,b]))
            draws=[len(np.unique(rng.integers(n,size=episodes))) for _ in range(1000)]
            rows.append(dict(series=n,steps=b,episodes_with_actions=episodes,expected_unique=expected,
                coverage_pct=100*expected/n,mc_mean=np.mean(draws),mc_p025=np.quantile(draws,.025),
                mc_p975=np.quantile(draws,.975),max_distinct=min(n,episodes)))
    pd.DataFrame(rows).to_csv(OUT/'sampler_coverage.csv',index=False)


def aggregate():
    roster=pd.read_csv(OUT/'ppo_roster.csv')
    val=set(roster.loc[roster.validation_representative,'sku'])
    assert len(roster)==100 and len(val)==10
    chunks=[]
    for method in ['arimax','song']:
        for seed in cfg['seeds']:
            f=pd.read_csv(OUT/f'ppo_{method}_{seed}.csv')
            assert set(f.sku)==val and set(f.steps)==set(budgets)
            assert set(f.simulator)==set(cfg['simulators']) and set(f.seed)=={seed} and set(f.branch)=={method}
            assert len(f)==len(val)*len(budgets)*2 and not f.duplicated(['sku','steps','simulator']).any()
            assert np.isfinite(f[['revenue','grid','training_seconds']]).all().all()
            assert f.groupby('steps').train_series_seen.first().is_monotonic_increasing
            chunks.append(f)
    full=pd.concat(chunks,ignore_index=True)
    assert full.groupby(['seed','sku','simulator']).grid.nunique().max()==1
    grid_check = pd.read_csv(OUT/'grid_validation_counts.csv')
    primary = full[['seed','sku','simulator','grid']].drop_duplicates()
    match = primary.merge(grid_check,on=['seed','sku','simulator'],validate='one_to_one')
    assert len(match)==len(primary)==len(val)*len(cfg['seeds'])*2
    np.testing.assert_allclose(match.grid,match.grid_revenue,rtol=1e-12)
    assert match.decisions.eq(20).all()
    assert match.grid_candidates.between(20*41,20*42).all()
    runs=full.groupby(['branch','seed','steps','simulator']).agg(
        revenue=('revenue','sum'),grid=('grid','sum'),
        train_series_seen=('train_series_seen','first'),training_seconds=('training_seconds','first')).reset_index()
    runs['relative_pct']=100*(runs.revenue/runs.grid-1)
    runs.to_csv(OUT/'budget_by_seed.csv',index=False)
    summary=runs.groupby(['branch','simulator','steps']).agg(
        mean_pct=('relative_pct','mean'),sd_pct=('relative_pct','std'),mean_revenue=('revenue','mean'),
        sd_revenue=('revenue','std'),grid_mean=('grid','mean'),seen_min=('train_series_seen','min'),
        seen_max=('train_series_seen','max'),mean_training_s=('training_seconds','mean')).reset_index()
    summary.to_csv(OUT/'budget_summary.csv',index=False)
    fig,axes=plt.subplots(1,2,figsize=(9.6,3.5),sharey=True,layout='constrained')
    for ax,sim,title in zip(axes,cfg['simulators'],['Gaussian','Kernel có thành phần trễ (0,75)']):
        for name,color,marker,label in [('arimax','#24558c','o','PPO + ARIMAX'),('song','#ae541f','s','PPO + Song')]:
            d=summary.loc[summary.branch.eq(name)&summary.simulator.eq(sim)].sort_values('steps')
            ax.errorbar(d.steps/1000,d.mean_pct,yerr=d.sd_pct,marker=marker,color=color,lw=1.5,
                        capsize=2,markersize=4,label=label)
        ax.axhline(0,color='#41474c',lw=1,ls='--',label='Lưới ARIMAX')
        ax.set_xscale('log',base=2)
        ax.set_xticks(np.array(budgets)/1000,['2','8','16','33','66','100','200'],fontsize=8)
        ax.set_xlabel('Nghìn bước tương tác (thang log)')
        ax.set_title(title,fontsize=11)
        ax.grid(axis='y',alpha=.22)
        ax.spines[['top','right']].set_visible(False)
    axes[0].set_ylabel('Doanh thu so với lưới (%)')
    axes[1].legend(loc='best',fontsize=7)
    fig.savefig(OUT/'budget_curve.png',dpi=210)
    plt.close(fig)
    identity=dict(protocol_sha256=digest(PROTOCOL),extension_sha256=digest(EXTENSION),python=platform.python_version(),
        packages={k:version(k) for k in ['torch','numpy','pandas','matplotlib','stable-baselines3','gymnasium','threadpoolctl','pydantic']},
        training_program_sha256=digest(Path(__file__).with_name('ppo_budget_validation.py')),
        keys=sorted(val),steps_per_branch_seed=budgets[-1],total_training_interactions=2*len(cfg['seeds'])*budgets[-1],
        evaluation='paired validation only; rewards simulated, no reuse of external or historical test labels')
    (OUT/'budget_audit.json').write_text(json.dumps(identity,indent=2)+'\n',encoding='utf8')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--coverage-only',action='store_true')
    a=p.parse_args()
    coverage()
    if not a.coverage_only:
        aggregate()
