"""Paired PPO budget experiment on training-selected M5 V2 series.
Run from the repo: python -m experiments.ppo_budget_validation --help.
Cache is temporary and must be a trusted directory created for this run.
"""
import argparse
import copy
import gzip
import hashlib
import json
import math
from pathlib import Path
import pickle
import time
import zipfile

import numpy as np
import pandas as pd
import torch
from stable_baselines3 import PPO
from threadpoolctl import threadpool_limits

from experiments.comparison_v3.common import ROOT, digest
from experiments.comparison_v3.pricing import PricingEnvironment, rollout
from experiments.comparison_v3.pricing_models import (
    ArimaxAdapter, FastKernel, LagAdjustedKernelSimulator, Series, SongAdapter, season,
)
from experiments.song_forecast import SongTransformer

PROTOCOL = Path(__file__).with_name('test_reuse_ppo_protocol.json')
SPEC = json.loads(PROTOCOL.read_text(encoding='utf-8'))
CFG = SPEC['ppo']
EXTENSION = json.loads(Path(__file__).with_name('ppo_budget_extension.json').read_text(encoding='utf-8'))
OUT = ROOT / 'experiments/report/test_reuse_ppo_budget'
MODELS = ROOT / 'final_system/runtime/models'


def prepare(archive, cache):
    if digest(archive) != SPEC['v2_sha256']:
        raise ValueError('V2 archive hash mismatch')
    bundle = MODELS / f"models-{SPEC['bundle_sha256']}.json.gz"
    if digest(bundle) != SPEC['bundle_sha256']:
        raise ValueError('Model archive hash mismatch')
    with gzip.open(bundle) as f:
        fitted = json.load(f)['m5']
    series, surfaces, scalers, roster_rows = {}, {}, {}, []
    features, targets = [], []
    with zipfile.ZipFile(archive) as z:
        files = sorted(x for x in z.namelist() if '/m5/weekly_' in x)
        assert len(files) == CFG['stores']
        for name in files:
            cols = ['sku','week','qty','price','split','event_days','snap_days','observed_sales']
            panel = pd.read_csv(z.open(name), usecols=cols, parse_dates=['week'])
            # Discard every post-training quantity, price and flag before selection.
            train = panel.loc[panel.split.eq('train')].copy()
            calendar = panel.loc[panel.split.eq('validation'), ['sku','week','event_days','snap_days']]
            groups = train.groupby('sku', sort=False)
            chosen = []
            for sku in sorted(groups.groups, key=lambda x: hashlib.sha256(x.encode()).digest()):
                state = fitted[sku]['arimax']
                if state is None:
                    continue
                g = groups.get_group(sku).sort_values('week')
                obs = g.loc[g.observed_sales]
                p, n = g.price.to_numpy(), len(g)
                if len(obs) < 12 or obs.price.nunique() < 2 or not (p[-12:] > 0).all():
                    continue
                starts = np.array([i for i in range(12,n-19) if (p[i-12:i] > 0).all()])
                if not starts.size:
                    continue
                val = calendar.loc[calendar.sku.eq(sku)].sort_values('week').iloc[:20]
                assert len(val) == 20
                dates = tuple(pd.concat([g.week,val.week]))
                st = {key: float(value) for key,value in (
                    ('qty_mean',obs.qty.mean()),('qty_std',max(obs.qty.std(ddof=0),1e-6)),
                    ('price_mean',obs.price.mean()),('price_std',max(obs.price.std(ddof=0),1e-6)))}
                scalers[sku] = st
                item = Series(sku,dates,g.qty.to_numpy(),p,
                    np.r_[g.event_days,val.event_days],np.r_[g.snap_days,val.snap_days],
                    n,n,-1,state,starts)
                series[sku] = item
                chosen.append(sku)
                roster_rows.append({'sku':sku,'store':sku.split('@')[-1],
                    'train_qty':float(g.qty.sum()),'train_observed':len(obs),'train_starts':len(starts)})
                if len(chosen) == CFG['per_store']:
                    break
            assert len(chosen) == CFG['per_store']
            surfaces.update(FastKernel().fit(train.loc[train.sku.isin(chosen)]).surfaces)
    sim = FastKernel()
    sim.surfaces = surfaces
    roster = pd.DataFrame(roster_rows)
    representatives = roster.sort_values(['train_qty','sku'],ascending=[False,True]).drop_duplicates('store').sku
    roster['validation_representative'] = roster.sku.isin(representatives)
    roster.to_csv(OUT/'ppo_roster.csv',index=False)
    with (cache/'pilot.pkl').open('wb') as f:
        pickle.dump((series,sim,scalers,sorted(representatives)), f)
    # Pretrain with the same zero promotion inputs used by the V3 simulator.
    for sku,item in sorted(series.items()):
        st = scalers[sku]
        for t in range(12,item.n_train):
            prices = item.prices[t-12:t+1]
            if not (prices > 0).all():
                continue
            dates = season(str(item.dates[t].date()))
            h, c = np.zeros((12,9),np.float32), np.zeros(8,np.float32)
            h[:,0] = (item.qty[t-12:t]-st['qty_mean'])/st['qty_std']
            h[:,1] = (prices[:-1]-st['price_mean'])/st['price_std']
            h[:,2:6], c[1:5] = dates[:-1],dates[-1]
            h[:,6],h[:,7] = item.event[t-12:t]/7,item.snap[t-12:t]/7
            c[0],c[5],c[6] = (prices[-1]-st['price_mean'])/st['price_std'],item.event[t]/7,item.snap[t]/7
            features.append((h,c))
            targets.append((item.qty[t]-st['qty_mean'])/st['qty_std'])
    torch.manual_seed(42)
    net = SongTransformer()
    optimizer = torch.optim.Adam(net.parameters(),lr=.001)
    history,current = [torch.tensor(np.stack(x)) for x in zip(*features)]
    y = torch.tensor(targets,dtype=torch.float32)
    curve = []
    for epoch in range(1,6):
        sse = 0.
        for ids in torch.randperm(len(y)).split(256):
            optimizer.zero_grad()
            loss = torch.nn.functional.mse_loss(net(history[ids],current[ids]),y[ids])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
            optimizer.step()
            sse += float(loss.detach())*len(ids)
        curve.append({'epoch':epoch,'training_windows':len(y),'standardized_mse':sse/len(y)})
        pd.DataFrame(curve).to_csv(OUT/'song_pretraining.csv',index=False)
        print('Song pretrain',curve[-1],flush=True)
    torch.save(net.state_dict(),cache/'song.pt')


class ActionCoverage(PricingEnvironment):
    def step(self,action):
        self.acted.add(self.item.sku)
        return super().step(action)


def count_grid(cache):
    with (cache/'pilot.pkl').open('rb') as f:
        series, gaussian, _, keys = pickle.load(f)
    roster = sorted(series)
    states = {k:v.state for k,v in series.items()}
    lag = LagAdjustedKernelSimulator(.75,ratio_limit=2.)
    lag.surfaces = gaussian.surfaces
    rows = []
    for seed in CFG['seeds']:
        for sim_name, sim in [('gaussian',gaussian),('lag_0.75',lag)]:
            for sku in keys:
                agent = ArimaxAdapter(states,roster)
                value,steps = rollout(series[sku],sim,'arimax_grid',agent,None,seed,split='validation')
                lo,hi = states[sku]['price_min'],states[sku]['price_max']
                grid = np.linspace(lo,hi,41)
                surface = sim.surfaces[sku]
                current = float(np.clip(steps[0]['previous_price'],surface.price_min,surface.price_max))
                candidates = 0
                for step in steps:
                    candidates += len(np.unique(np.r_[grid,current]))
                    current = step['price']
                rows.append(dict(seed=seed,simulator=sim_name,sku=sku,decisions=len(steps),
                                 grid_candidates=candidates,grid_revenue=value))
    pd.DataFrame(rows).to_csv(OUT/'grid_validation_counts.csv',index=False)


def train(cache,kind,seed):
    with (cache/'pilot.pkl').open('rb') as f:
        series,sim,scalers,keys = pickle.load(f)
    roster = sorted(series)
    states = {k:v.state for k,v in series.items()}
    weights = torch.load(cache/'song.pt',weights_only=True) if kind == 'song' else None
    def adapter(snapshot):
        return SongAdapter(snapshot,scalers,seed) if kind == 'song' else ArimaxAdapter(states,roster)
    agent = adapter(weights)
    scale = max(1.,np.mean([np.mean(x.quantities*np.exp(x.log_prices)) for x in sim.surfaces.values()]))
    lag = LagAdjustedKernelSimulator(.75,ratio_limit=2.)
    lag.surfaces = sim.surfaces
    env = ActionCoverage(series,sim,agent,kind,scale,seed)
    env.acted = set()
    arch = [256]*3 if kind == 'song' else [32]*2
    policy = PPO('MlpPolicy',env,device='cpu',seed=seed,n_steps=256,batch_size=64,n_epochs=6,
        learning_rate=.0003,gamma=.99,gae_lambda=.95,clip_range=.2,ent_coef=0. if kind=='song' else .005,
        policy_kwargs={'net_arch':dict(pi=arch,vf=arch),'activation_fn':torch.nn.ReLU if kind=='song' else torch.nn.Tanh})
    rows,elapsed = [],0.
    for budget in [*CFG['checkpoints'], *EXTENSION['additional_checkpoints']]:
        before=time.perf_counter()
        policy.learn(total_timesteps=budget-policy.num_timesteps,reset_num_timesteps=False)
        elapsed += time.perf_counter()-before
        assert policy.num_timesteps == budget
        # Isolate eval initialization/dropout from the next training segment.
        with torch.random.fork_rng(devices=[]):
            snapshot = copy.deepcopy(agent.model.state_dict()) if kind=='song' else None
            for label,simulator in [('gaussian',sim),('lag_0.75',lag)]:
                for key in keys:
                    args = (series[key],simulator)
                    rev,_=rollout(*args,kind,adapter(snapshot),policy,seed,split='validation',log=False)
                    grid,_=rollout(*args,'arimax_grid',ArimaxAdapter(states,roster),None,seed,split='validation',log=False)
                    rows.append(dict(seed=seed,branch=kind,steps=budget,simulator=label,sku=key,
                        revenue=rev,grid=grid,train_series_seen=len(env.acted),training_seconds=elapsed))
        pd.DataFrame(rows).to_csv(OUT/f'ppo_{kind}_{seed}.csv',index=False)
        print(kind,seed,budget,round(elapsed),len(env.acted),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=['prepare','grid','arimax','song'])
    p.add_argument('--cache',type=Path,required=True)
    p.add_argument('--v2-zip',type=Path)
    p.add_argument('--seed',type=int,choices=CFG['seeds'])
    a=p.parse_args()
    torch.set_num_threads(1)
    threadpool_limits(limits=1)
    OUT.mkdir(parents=True,exist_ok=True)
    a.cache.mkdir(parents=True,exist_ok=True)
    if a.stage=='prepare':
        prepare(a.v2_zip,a.cache)
    elif a.stage=='grid':
        count_grid(a.cache)
    else:
        train(a.cache,a.stage,a.seed)


if __name__=='__main__':
    main()
