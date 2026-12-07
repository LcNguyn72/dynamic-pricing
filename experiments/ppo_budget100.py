"""Full-roster M5 validation with reloadable post-update PPO checkpoints."""
import argparse
import json
from pathlib import Path
import pickle
from tempfile import TemporaryDirectory
import time

import numpy as np
import pandas as pd
from stable_baselines3 import PPO
from threadpoolctl import threadpool_limits
import torch

from experiments.comparison_v3.common import ROOT, digest
from experiments.comparison_v3.pricing import rollout
from experiments.comparison_v3.pricing_models import ArimaxAdapter, LagAdjustedKernelSimulator, SongAdapter
from experiments.ppo_budget_validation import ActionCoverage, CFG, EXTENSION, OUT as PILOT_OUT

OUT = ROOT / 'experiments/report/ppo_budget100'
INPUTS = OUT / 'inputs'
BUDGETS = [*CFG['checkpoints'], *EXTENSION['additional_checkpoints']]
INPUT_HASHES = {
    'pilot.pkl': 'd3cd23a248358c392645d7f1e61a3d16f4d63a6b75c510d5f052cea9317d1bd7',
    'song.pt': 'fe6e73590d798e479506ec12c323176c2c8c4953a24c2b2f7c84882a39063fe1',
}


def load_inputs():
    for name, sha in INPUT_HASHES.items():
        if digest(INPUTS/name) != sha:
            raise ValueError(f'Prepared input changed: {name}')
    with (INPUTS/'pilot.pkl').open('rb') as f:
        series, gaussian, scalers, original_ten = pickle.load(f)
    roster = pd.read_csv(PILOT_OUT/'ppo_roster.csv')
    assert len(series) == len(roster) == 100 and set(series) == set(roster.sku)
    assert set(series) == set(gaussian.surfaces) == set(scalers)
    assert sorted(original_ten) == sorted(roster.loc[roster.validation_representative,'sku'])
    assert all(len(x.dates) == x.validation_start + 20 and x.test_start == -1 for x in series.values())
    return series, gaussian, scalers


def checkpoint(branch, seed, budget):
    return OUT/'checkpoints'/branch/f'seed_{seed}'/f'step_{budget:06d}'


def read_checkpoint(branch, seed, budget):
    path = checkpoint(branch,seed,budget)
    info = json.loads((path/'checkpoint.json').read_text(encoding='utf8'))
    assert (info['branch'],info['seed'],info['steps']) == (branch,seed,budget)
    expected = {'policy.zip','song_feedback.pt'} if branch=='song' else {'policy.zip'}
    assert set(info['files']) == expected and info['inputs']==INPUT_HASHES
    for name,sha in info['files'].items():
        if digest(path/name) != sha:
            raise ValueError(f'Checkpoint hash mismatch: {path/name}')
    return info


def train(branch, seed):
    if (checkpoint(branch,seed,BUDGETS[-1])/'checkpoint.json').exists():
        for budget in BUDGETS:
            read_checkpoint(branch,seed,budget)
        return
    series, sim, scalers = load_inputs()
    roster = sorted(series)
    if branch=='song':
        weights = torch.load(INPUTS/'song.pt',weights_only=True)
        agent = SongAdapter(weights,scalers,seed)
        architecture,activation,entropy = [256]*3,torch.nn.ReLU,0.
    else:
        agent = ArimaxAdapter({k:v.state for k,v in series.items()},roster)
        architecture,activation,entropy = [32]*2,torch.nn.Tanh,.005
    scale = max(1.,np.mean([np.mean(x.quantities*np.exp(x.log_prices)) for x in sim.surfaces.values()]))
    env = ActionCoverage(series,sim,agent,branch,scale,seed)
    env.acted = set()
    model = PPO('MlpPolicy',env,device='cpu',seed=seed,n_steps=256,batch_size=64,n_epochs=6,
                learning_rate=.0003,gamma=.99,gae_lambda=.95,clip_range=.2,ent_coef=entropy,
                policy_kwargs={'net_arch':dict(pi=architecture,vf=architecture),'activation_fn':activation})
    elapsed = 0.
    for budget in BUDGETS:
        start = time.perf_counter()
        model.learn(total_timesteps=budget-model.num_timesteps,reset_num_timesteps=False)
        elapsed += time.perf_counter()-start
        assert model.num_timesteps == budget
        path = checkpoint(branch,seed,budget)
        if path.exists():
            # A deterministic replay following interruption must recover the same policy.
            read_checkpoint(branch,seed,budget)
            with torch.random.fork_rng(devices=[]):
                import zipfile
                with zipfile.ZipFile(path/'policy.zip') as archive:
                    with archive.open('policy.pth') as payload:
                        prior = torch.load(payload,map_location='cpu',weights_only=True)
                for k,v in model.policy.state_dict().items():
                    assert torch.equal(v,prior[k]), (branch,seed,budget,k)
                if branch=='song':
                    prior = torch.load(path/'song_feedback.pt',weights_only=True)
                    for k,v in agent.model.state_dict().items():
                        assert torch.equal(v,prior[k]), (branch,seed,budget,k)
            continue
        path.parent.mkdir(parents=True,exist_ok=True)
        with TemporaryDirectory(dir=path.parent) as staging:
            staged = Path(staging)/'checkpoint'
            staged.mkdir()
            model.save(staged/'policy.zip')
            if branch=='song':
                torch.save(agent.model.state_dict(),staged/'song_feedback.pt')
            files = {p.name:digest(p) for p in staged.iterdir()}
            info = dict(branch=branch,seed=seed,steps=budget,train_series_seen=len(env.acted),
                        training_seconds=elapsed,files=files,inputs=INPUT_HASHES)
            (staged/'checkpoint.json').write_text(json.dumps(info,indent=2)+'\n',encoding='utf8')
            staged.rename(path)
        print(f'{branch}/{seed}: saved {budget} steps in {elapsed:.1f} training seconds',flush=True)


def simulators(gaussian):
    lag = LagAdjustedKernelSimulator(.75,ratio_limit=2.)
    lag.surfaces = gaussian.surfaces
    return [('gaussian',gaussian),('lag_0.75',lag)]


def grid_evaluation():
    series,gaussian,_ = load_inputs()
    roster = sorted(series)
    states = {k:v.state for k,v in series.items()}
    rows = []
    for seed in CFG['seeds']:
        for label,sim in simulators(gaussian):
            for sku in roster:
                adapter = ArimaxAdapter(states,roster)
                total,steps = rollout(series[sku],sim,'arimax_grid',adapter,None,seed,split='validation')
                prices = np.linspace(states[sku]['price_min'],states[sku]['price_max'],41)
                surface = sim.surfaces[sku]
                current = np.clip(steps[0]['previous_price'],surface.price_min,surface.price_max)
                candidates = 0
                for step in steps:
                    candidates += len(np.unique(np.r_[prices,current]))
                    current = step['price']
                rows.append(dict(seed=seed,simulator=label,sku=sku,grid_revenue=total,
                                 decisions=len(steps),grid_candidates=candidates))
    frame = pd.DataFrame(rows)
    assert len(frame)==600 and frame.decisions.eq(20).all()
    frame.to_csv(OUT/'grid.csv.tmp',index=False)
    (OUT/'grid.csv.tmp').replace(OUT/'grid.csv')


def evaluate(branch,seed,budgets):
    series,gaussian,scalers = load_inputs()
    roster = sorted(series)
    states = {k:v.state for k,v in series.items()}
    for budget in budgets:
        info = read_checkpoint(branch,seed,budget)
        path = checkpoint(branch,seed,budget)
        policy = PPO.load(path/'policy.zip',device='cpu')
        assert policy.num_timesteps==budget
        weights = torch.load(path/'song_feedback.pt',weights_only=True) if branch=='song' else None
        rows=[]
        for name,sim in simulators(gaussian):
            for key in roster:
                # Fresh feedback history for every SKU, simulator and checkpoint.
                agent = SongAdapter(weights,scalers,seed) if branch=='song' else ArimaxAdapter(states,roster)
                rev,details = rollout(series[key],sim,branch,agent,policy,seed,split='validation')
                assert len(details)==20
                rows.append(dict(branch=branch,seed=seed,steps=budget,simulator=name,sku=key,
                                 revenue=rev,decisions=len(details),train_series_seen=info['train_series_seen'],
                                 training_seconds=info['training_seconds']))
        dest = OUT/'validation'/branch/f'seed_{seed}'
        dest.mkdir(parents=True,exist_ok=True)
        target=dest/f'step_{budget:06d}.csv'
        tmp=target.with_suffix('.csv.tmp')
        pd.DataFrame(rows).to_csv(tmp,index=False)
        tmp.replace(target)
        print(f'{branch}/{seed}: reloaded and scored {budget} on 100 x 20 x 2 decisions',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=['train','score','run','grid'])
    p.add_argument('--branch',choices=['arimax','song'])
    p.add_argument('--seed',type=int,choices=CFG['seeds'])
    p.add_argument('--steps',type=int,choices=BUDGETS,nargs='+')
    args=p.parse_args()
    if args.mode!='grid' and (args.seed is None or args.branch is None):
        p.error('Choose a branch and seed.')
    torch.set_num_threads(1)
    threadpool_limits(limits=1)
    if args.mode=='grid':
        grid_evaluation()
    if args.mode in ['train','run']:
        train(args.branch,args.seed)
    if args.mode in ['score','run']:
        evaluate(args.branch,args.seed,args.steps or BUDGETS)

