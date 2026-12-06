"""Verify all 42 checkpoints, all validation keys, and the earlier 10-series run."""
from importlib.metadata import version
import json
import platform

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from experiments.comparison_v3.common import digest
from experiments.ppo_budget100 import BUDGETS, CFG, INPUT_HASHES, OUT, PILOT_OUT, checkpoint, read_checkpoint

KEYS = ['branch','seed','steps','simulator','sku']


def compare_previous(full,representatives):
    previous = pd.concat([pd.read_csv(PILOT_OUT/f'ppo_{b}_{s}.csv')
                          for b in ['arimax','song'] for s in CFG['seeds']],ignore_index=True)
    both = full.loc[full.sku.isin(representatives)].merge(previous,on=KEYS,how='outer',
                validate='one_to_one',indicator=True,suffixes=('_100','_10'))
    assert len(both)==840 and both['_merge'].eq('both').all()
    both['revenue_delta']=both.revenue_100-both.revenue_10
    both['grid_delta']=both.grid_revenue-both.grid
    np.testing.assert_allclose(both.grid_revenue,both.grid,rtol=1e-10,atol=1e-8)
    np.testing.assert_allclose(both.revenue_100,both.revenue_10,rtol=1e-8,atol=1e-7)
    assert (both.train_series_seen_100==both.train_series_seen_10).all()
    both[KEYS+['revenue_100','revenue_10','revenue_delta','grid_delta']].to_csv(
        OUT/'check_original10.csv',index=False)
    return len(both),float(both.revenue_delta.abs().max())


def draw(summary):
    fig,axes=plt.subplots(1,2,figsize=(9.6,3.5),sharey=True,layout='constrained')
    for ax,(sim,title) in zip(axes,[('gaussian','Gaussian'),('lag_0.75','Kernel có thành phần trễ (0,75)')]):
        for branch,label,marker,color in [('arimax','PPO + ARIMAX','o','#1D5688'),('song','PPO + Song','s','#AC481D')]:
            rows=summary.loc[summary.branch.eq(branch)&summary.simulator.eq(sim)].sort_values('steps')
            ax.errorbar(rows.steps/1000,rows.mean_pct,yerr=rows.sd_pct,label=label,
                        color=color,marker=marker,markersize=4,capsize=2.5,lw=1.45)
        ax.axhline(0,color='#333333',lw=1,ls='--',label='Lưới ARIMAX')
        ax.set_xscale('log',base=2)
        ax.set_xticks(np.array(BUDGETS)/1000,['2','8','16','33','66','100','200'],fontsize=9)
        ax.set_title(title,fontsize=12)
        ax.set_xlabel('Nghìn bước tương tác (thang log)')
        ax.grid(axis='y',alpha=.22)
        ax.spines[['top','right']].set_visible(False)
    axes[0].set_ylabel('Doanh thu so với lưới (%)')
    axes[1].legend(fontsize=8,loc='best')
    fig.savefig(OUT/'budget_curve.png',dpi=240)
    plt.close(fig)


def main():
    original=pd.read_csv(PILOT_OUT/'ppo_roster.csv')
    assert len(original)==100 and original.sku.nunique()==100 and original.store.nunique()==10
    assert original.groupby('store').size().eq(10).all()
    original.assign(scored_full_validation=True).to_csv(OUT/'roster.csv',index=False)
    grid=pd.read_csv(OUT/'grid.csv')
    assert len(grid)==600 and grid.decisions.eq(20).all() and grid.grid_candidates.between(820,840).all()
    assert np.isfinite(grid.grid_revenue).all() and (grid.grid_revenue>=0).all()
    chunks,manifest=[],[]
    for branch in ['arimax','song']:
        for seed in CFG['seeds']:
            for budget in BUDGETS:
                path=checkpoint(branch,seed,budget)
                info=read_checkpoint(branch,seed,budget)
                scores=OUT/'validation'/branch/f'seed_{seed}'/f'step_{budget:06d}.csv'
                f=pd.read_csv(scores)
                assert set(f.branch)=={branch} and set(f.seed)=={seed} and set(f.steps)=={budget}
                assert len(f)==200 and not f.duplicated(['sku','simulator']).any()
                assert set(f.sku)==set(original.sku) and set(f.simulator)==set(CFG['simulators'])
                assert f.decisions.eq(20).all() and set(f.train_series_seen)=={info['train_series_seen']}
                assert np.isfinite(f.revenue).all() and (f.revenue>=0).all()
                chunks.append(f)
                manifest.append(dict(branch=branch,seed=seed,steps=budget,folder=path.relative_to(OUT).as_posix(),
                    policy_sha256=info['files']['policy.zip'],song_sha256=info['files'].get('song_feedback.pt'),
                    scores_sha256=digest(scores)))
    pd.DataFrame(manifest).to_csv(OUT/'checkpoint_index.csv',index=False)
    full=pd.concat(chunks,ignore_index=True).merge(grid.drop(columns='decisions'),
              on=['sku','simulator','seed'],how='left',validate='many_to_one')
    assert len(full)==8400 and full.grid_revenue.notna().all() and not full.duplicated(KEYS).any()
    checked,max_diff=compare_previous(full,original.loc[original.validation_representative,'sku'])
    runs=full.groupby(KEYS[:-1],as_index=False).agg(
        revenue=('revenue','sum'),grid=('grid_revenue','sum'),series=('sku','nunique'),decisions=('decisions','sum'),
        candidates=('grid_candidates','sum'),training_s=('training_seconds','first'),seen=('train_series_seen','first'))
    assert runs.series.eq(100).all() and runs.decisions.eq(2000).all() and (runs.grid>0).all()
    runs['gap_pct']=100*(runs.revenue/runs.grid-1)
    runs.to_csv(OUT/'by_seed.csv',index=False)
    summary=runs.groupby(['branch','simulator','steps'],as_index=False).agg(
        mean_pct=('gap_pct','mean'),sd_pct=('gap_pct','std'),mean_revenue=('revenue','mean'),sd_revenue=('revenue','std'),
        mean_grid=('grid','mean'),wins=('gap_pct',lambda x:(x>0).sum()),mean_training_s=('training_s','mean'),
        seed_count=('seed','nunique'))
    assert summary.seed_count.eq(3).all()
    summary.to_csv(OUT/'summary.csv',index=False)
    draw(summary)
    audit=dict(inputs=INPUT_HASHES,checkpoints_per_branch_seed=BUDGETS,seed_values=CFG['seeds'],checkpoint_count=len(manifest),
        protected_ten_episodes_checked=checked,max_absolute_revenue_difference_ten=max_diff,
        policy_validation_decisions=int(full.decisions.sum()),full_run_training_interactions=2*3*BUDGETS[-1],
        validation_weeks=20,series=100,scoring='disjoint validation weeks on the same training-selected series; one fixed grid per seed, simulator and SKU',
        python=platform.python_version(),packages={x:version(x) for x in ['torch','stable-baselines3','numpy','pandas','gymnasium']})
    (OUT/'audit.json').write_text(json.dumps(audit,indent=2)+'\n',encoding='utf8')
    print(json.dumps(audit,indent=2))


if __name__=='__main__':
    main()

