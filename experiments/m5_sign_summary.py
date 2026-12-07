"""Audit recorded test actions, aggregate paired simulated revenue and ARIMAX sign transitions."""
import json
from pathlib import Path
from importlib.metadata import version
import platform
import numpy as np
import pandas as pd

from experiments.comparison_v3.common import SEEDS, digest, paired_interval
from experiments.m5_sign_ablation import SIMS, BRANCHES, TOL
from experiments.m5_sign_cohort import OUT, STORES, REASONS, V2_SHA


def aggregate():
    scope=pd.read_csv(OUT/'pricing_roster.csv').sku
    strict_scope=set(pd.read_csv(OUT/'roster.csv').sku)
    cohort=json.loads((OUT/'cohort_reconciled.json').read_text())
    assert scope.is_unique and len(scope)==cohort['pricing_eligible']
    coeff=pd.concat([pd.read_csv(OUT/'coefficients'/f'{s}.csv') for s in STORES],ignore_index=True)
    assert coeff.sku.is_unique and set(coeff.sku)==set(scope) and coeff.beta_bound.le(0).all()
    assert np.isfinite(coeff.select_dtypes('number').to_numpy()).all()
    feasible=coeff.beta_free.le(0)
    assert np.array_equal(coeff.loc[feasible,'beta_free'],coeff.loc[feasible,'beta_bound'])
    assert np.array_equal(np.sign(coeff.beta_free),np.sign(coeff.elasticity_ref_free))
    assert np.array_equal(np.sign(coeff.beta_bound),np.sign(coeff.elasticity_ref_bound))
    pos=coeff.beta_free.gt(0)
    sig=dict(series=len(coeff),positive_free=int(pos.sum()),positive_to_zero_exact=int((pos&coeff.beta_bound.eq(0)).sum()),
             positive_to_near_zero=int((pos&coeff.beta_bound.ge(-TOL)).sum()),
             positive_to_negative_exact=int((pos&coeff.beta_bound.lt(0)).sum()),
             positive_to_negative_tol=int((pos&coeff.beta_bound.lt(-TOL)).sum()),
             negative_free=int(coeff.beta_free.lt(0).sum()),zero_free=int(coeff.beta_free.eq(0).sum()),
             positive_constrained=int(coeff.beta_bound.gt(0).sum()),tolerance=TOL)
    (OUT/'signs.json').write_text(json.dumps(sig,indent=2),encoding='utf8')
    daily,groups,strict_rows,disagreements=[],[],[],[]
    affected_skus={sim:set() for sim in SIMS}
    index=coeff.set_index('sku')
    scopes=pd.concat([pd.read_csv(OUT/'reconciled_scope'/f'{s}.csv') for s in STORES])
    pd.crosstab(scopes.store,scopes.pricing_status).to_csv(OUT/'scope_by_store.csv')
    pd.crosstab(scopes.store,scopes.forecast_status).to_csv(OUT/'forecast_status_by_store.csv')
    nfiles=0
    for store in STORES:
        wanted=sorted(coeff.loc[coeff.store.eq(store),'sku'])
        for seed in SEEDS:
            for sim in SIMS:
                path=OUT/'actions'/store/f'{sim}_seed{seed}.npz'
                stamp=json.loads(path.with_suffix('.json').read_text())
                assert stamp['sha256']==digest(path)
                with np.load(path,allow_pickle=False) as z:
                    sku,week,p,q,limits,controls=[z[k] for k in ['sku','week','prices','units','bounds','controls']]
                    assert list(z['branches'])==list(BRANCHES)
                assert list(sku)==wanted and list(week)==list(pd.date_range('2015-08-03',periods=20,freq='7D').strftime('%Y-%m-%d'))
                assert p.shape==q.shape==(2,len(wanted),20)
                low,high=limits.T
                assert (high>low).all() and (q>=0).all()
                position=(p-low[:,None])/(high-low)[:,None]
                assert position.min()>=-TOL and position.max()<=1+TOL
                betapos=index.loc[sku,'beta_free'].gt(0).to_numpy()
                strict=np.array([s in strict_scope for s in sku])
                differs=np.abs(position[0]-position[1])>TOL
                affected_skus[sim].update(sku[differs.any(axis=1)])
                disagreements.append(dict(store=store,seed=seed,simulator=sim,decisions=len(sku)*20,
                                          episodes=len(sku),different_actions=int(differs.sum()),
                                          different_episodes=int(differs.any(axis=1).sum())))
                for j,method in enumerate(BRANCHES):
                    rev=(p[j]*q[j]).sum(axis=1)
                    hi=position[j]>=1-TOL
                    lo=position[j]<=TOL
                    changed=np.abs(np.diff(position[j],axis=1))>TOL
                    assert not (hi&lo).any()
                    for grp,mask in [('all',np.ones(len(sku),bool)),('beta_free_positive',betapos),('beta_free_nonpositive',~betapos)]:
                        groups.append(dict(store=store,seed=seed,simulator=sim,method=method,group=grp,
                             series=int(mask.sum()),decisions=int(mask.sum())*20,transitions=int(mask.sum())*19,
                             upper=int(hi[mask].sum()),lower=int(lo[mask].sum()),changed=int(changed[mask].sum()),
                             static_series=int((~changed[mask].any(axis=1)).sum()),
                             always_upper=int(hi[mask].all(axis=1).sum()),revenue=float(rev[mask].sum())))
                    daily.append(dict(store=store,simulator=sim,method=method,seed=seed,revenue=float(rev.sum())))
                    strict_rows.append(dict(store=store,simulator=sim,method=method,seed=seed,
                                            revenue=float(rev[strict].sum()),series=int(strict.sum())))
                for j,name in enumerate(['fixed_upper','fixed_initial_grid']):
                    daily.append(dict(store=store,simulator=sim,method=name,seed=seed,revenue=float(controls[:,j].sum())))
                nfiles+=1
    pd.DataFrame(daily).to_csv(OUT/'revenue_by_store.csv',index=False)
    runs=pd.DataFrame(daily).groupby(['simulator','method','seed']).revenue.sum().reset_index()
    runs.to_csv(OUT/'revenue_by_seed.csv',index=False)
    contrasts=[]
    for sim in SIMS:
        ss=runs.loc[runs.simulator.eq(sim)]
        for a,b in [('nonpositive','unrestricted'),('unrestricted','fixed_upper'),('unrestricted','fixed_initial_grid')]:
            row=paired_interval(ss,a,b)
            row.update(simulator=sim,mean_a=ss.loc[ss.method.eq(a),'revenue'].mean(),
                       sd_a=ss.loc[ss.method.eq(a),'revenue'].std(),mean_b=ss.loc[ss.method.eq(b),'revenue'].mean(),
                       sd_b=ss.loc[ss.method.eq(b),'revenue'].std())
            contrasts.append(row)
    pd.DataFrame(contrasts).to_csv(OUT/'contrasts.csv',index=False)
    strict_runs=pd.DataFrame(strict_rows).groupby(['simulator','method','seed']).sum(numeric_only=True).reset_index()
    assert strict_runs.series.eq(len(strict_scope)).all()
    strict_runs.to_csv(OUT/'strict_revenue_by_seed.csv',index=False)
    strict_contrasts=[dict(simulator=sim,**paired_interval(strict_runs.loc[strict_runs.simulator.eq(sim)],
                                                           'nonpositive','unrestricted')) for sim in SIMS]
    pd.DataFrame(strict_contrasts).to_csv(OUT/'strict_contrasts.csv',index=False)
    gf=pd.DataFrame(groups)
    byseed=gf.groupby(['simulator','method','group','seed']).sum(numeric_only=True).reset_index()
    byseed.to_csv(OUT/'action_counts_by_seed.csv',index=False)
    act=byseed.groupby(['simulator','method','group']).agg(
        decisions=('decisions','sum'),transitions=('transitions','sum'),series_episodes=('series','sum'),
        upper=('upper','sum'),lower=('lower','sum'),changed=('changed','sum'),
        static_episodes=('static_series','sum'),always_upper=('always_upper','sum')).reset_index()
    for name,count,denom in [('upper_pct','upper','decisions'),('lower_pct','lower','decisions'),
                              ('change_pct','changed','transitions'),('static_pct','static_episodes','series_episodes'),
                              ('always_upper_pct','always_upper','series_episodes')]:
        act[name]=100*act[count]/act[denom]
    assert (act.loc[act.group.eq('all'),'decisions']==len(scope)*20*len(SEEDS)).all()
    act.to_csv(OUT/'action_summary.csv',index=False)
    gap=pd.DataFrame(disagreements).groupby('simulator').sum(numeric_only=True).drop(columns='seed')
    gap['unique_skus_with_price_difference']=[len(affected_skus[s]) for s in gap.index]
    gap['different_pct']=100*gap.different_actions/gap.decisions
    gap.to_csv(OUT/'policy_action_differences.csv')
    baseline=runs[runs.method.eq('unrestricted')].groupby('simulator').revenue.agg(['mean','std'])/1e6
    report={'gaussian':(12.562,.055),'lag_0.75':(12.557,.630)}
    checks={sim:dict(mean_million=baseline.loc[sim,'mean'],sd_million=baseline.loc[sim,'std'],
                     report_mean=ref[0],report_sd=ref[1],matches_print_precision=bool(
                     np.allclose(baseline.loc[sim,['mean','std']],ref,atol=.0005,rtol=0)))
            for sim,ref in report.items()}
    audit=dict(cohort=cohort,pairs=5,trace_files=nfiles,decision_count=len(scope)*20*len(SEEDS)*2*2,
               weeks=20,baseline_report_checks=checks,release_sha256=V2_SHA,
               source_hashes={p.name:digest(p) for p in [Path(__file__),Path(__file__).with_name('m5_sign_ablation.py'),
                      Path(__file__).with_name('m5_sign_cohort.py'),Path(__file__).with_name('m5_sign_reconcile.py')]},
               strict_cohort=json.loads((OUT/'cohort.json').read_text()),python=platform.python_version(),
               packages={k:version(k) for k in ['statsmodels','numpy','pandas','scipy']})
    (OUT/'audit.json').write_text(json.dumps(audit,indent=2)+'\n',encoding='utf8')
    print(json.dumps({'signs':sig,'baseline_checks':checks,'paired_revenue':contrasts[:1]+contrasts[3:4]}))


if __name__=='__main__':
    aggregate()
