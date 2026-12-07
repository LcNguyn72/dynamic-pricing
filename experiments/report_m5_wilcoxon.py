"""Paired signed-rank analysis of saved M5 pricing decisions."""
from itertools import product
from math import erfc, exp, log, log10, pi, sqrt

import numpy as np
import pandas as pd

from experiments.comparison_v3.common import DEFAULT_OUTPUT, ROOT, SEEDS, read_json

OUT = ROOT / 'output/report_revision_support/m5_price_behavior'
PAIRS = [('arimax_grid', m) for m in ('song_ppo_feedback', 'arimax_ppo', 'fixed_upper',
                                      'fixed_mean', 'fixed_lower', 'fixed_validation')]
PAIRS.append(('arimax_ppo', 'song_ppo_feedback'))


def log_two_sided_normal(z):
    if z < 8:
        return log(erfc(z / sqrt(2)))
    # Mills ratio expansion, evaluated in log space to avoid underflow.
    term = series = 1.
    for k in range(1, 13):
        term *= -(2*k-1) / z**2
        series += term
    return log(2) - z*z/2 - log(z) - log(2*pi)/2 + log(series)


def signed_rank(differences, exact=False, resolution=.01):
    # Quantize differences, then rank integer magnitudes to handle ties.
    values = np.asarray(differences,dtype=float)
    if not values.size or not np.isfinite(values).all() or not np.isfinite(resolution) or resolution <= 0:
        raise ValueError('Signed ranks require finite differences and positive precision')
    quantized = np.rint(values * (1 / resolution))
    if np.any(abs(quantized) >= 2**53):
        raise ValueError('Precision exceeds exact integer representation')
    rounded = quantized.astype(np.int64)
    nonzero = rounded[rounded != 0]
    ranks = pd.Series(abs(nonzero)).rank().to_numpy()
    positive = ranks[nonzero > 0].sum()
    negative = ranks[nonzero < 0].sum()
    if not len(ranks):
        log_p = 0.
    elif exact:
        observed = abs(positive-negative)
        extremes = sum(abs(np.dot(ranks, signs)) >= observed
                       for signs in product((-1, 1), repeat=len(ranks)))
        log_p = log(extremes / (2**len(ranks)))
    else:
        z = max(0., abs(positive-negative)/2-.5) / (np.linalg.norm(ranks)/2)
        log_p = log_two_sided_normal(z)
    return dict(n=len(rounded), n_nonzero=len(nonzero), wins=int(sum(rounded>0)),
                ties=int(sum(rounded==0)), losses=int(sum(rounded<0)),
                w=min(positive, negative), median_usd=np.median(rounded)/(1 / resolution),
                rank_biserial=(positive-negative)/ranks.sum() if len(ranks) else 0.,
                log_p=log_p)


def p_label(log_p):
    power = log_p/log(10)
    order = int(np.floor(power))
    if order >= -3:
        return f'{exp(log_p):.5f}'
    return f'{10**(power-order):.3f}e{order}'


def missing_policies():
    rows = []
    path = DEFAULT_OUTPUT / 'pricing'
    for simulator in ('gaussian', 'lag_0.75'):
        for seed in SEEDS:
            for file in sorted((path / f'seed_{seed}' / 'decisions').glob(f'*_{simulator}.csv.gz')):
                data = pd.read_csv(file, usecols=['method', 'sku', 'week', 'revenue'])
                data = data.loc[data.method.isin(['arimax_ppo', 'fixed_mean'])]
                assert not data.duplicated(['method','sku','week']).any()
                grouped = data.groupby(['sku','method']).revenue.agg(['sum','size'])
                assert grouped['size'].eq(20).all()
                totals = grouped['sum'].unstack()
                assert totals.notna().all().all()
                rows.append(totals.reset_index().assign(simulator=simulator, seed=seed))
        print(f'{simulator}: aggregated ARIMAX PPO and fixed mean', flush=True)
    return pd.concat(rows, ignore_index=True)


def main():
    assert signed_rank([1, 2, 3], exact=True)['log_p'] == log(.25)
    assert signed_rank([1, -1, 0], exact=True)['log_p'] == 0
    base = pd.read_csv(OUT/'series_seed.csv.gz')
    keys = ['simulator','seed','sku']
    data = base.merge(missing_policies(), on=keys, validate='one_to_one')
    scope = read_json(DEFAULT_OUTPUT/'pricing/scope.json')
    roster = set(scope['series'])
    assert len(data) == len(base) == len(roster)*2*len(SEEDS)
    assert all(set(g.sku)==roster for _,g in data.groupby(['simulator','seed']))
    assert data.store.eq(data.sku.str.rsplit('@',n=1).str[-1]).all()
    frozen = pd.read_csv(DEFAULT_OUTPUT/'pricing/store_runs.csv')
    totals = data.groupby(['simulator','seed','store'])[['arimax_ppo','fixed_mean']].sum().stack()
    frozen = frozen.loc[frozen.method.isin(['arimax_ppo','fixed_mean'])].set_index(['simulator','seed','store','method'])
    assert len(totals)==len(frozen) and np.allclose(totals,frozen.revenue.reindex(totals.index))
    result = []
    for sim, sample in data.groupby('simulator'):
        for method, reference in PAIRS:
            diff = sample.assign(delta=sample[method]-sample[reference])
            sku = diff.groupby('sku').delta.mean()
            store_seed = diff.groupby(['store','seed']).delta.sum()
            stores = store_seed.groupby('store').mean()
            assert (len(sku),len(stores),len(store_seed)) == (18055,10,50)
            for unit, values in [('series',sku),('store',stores),('store_seed',store_seed)]:
                result.append(dict(simulator=sim,method=method,reference=reference,unit=unit,
                                   **signed_rank(values,exact=unit=='store')))
    report = pd.DataFrame(result)
    for _, group in report.groupby('unit'):
        order = group.sort_values('log_p')
        adjusted = np.minimum(0,np.maximum.accumulate(order.log_p.to_numpy()+np.log(np.arange(len(order),0,-1))))
        report.loc[order.index,'log_p_holm'] = adjusted
    for field in ('log_p','log_p_holm'):
        report[field.replace('log_','')]=report[field].map(p_label)
        report['log10_'+field.replace('log_','')]=report[field]/log(10)
    report.to_csv(OUT/'wilcoxon_pairs.csv',index=False)
    print(report[['simulator','method','reference','unit','w','median_usd','p','p_holm']].to_string(index=False))


if __name__ == '__main__':
    main()
