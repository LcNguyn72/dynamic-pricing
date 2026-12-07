"""Supplementary action audit and fixed-price controls for frozen M5 runs."""
from concurrent.futures import ProcessPoolExecutor
import hashlib
from types import SimpleNamespace

import numpy as np
import pandas as pd
from experiments.comparison_v3.common import DEFAULT_OUTPUT, ROOT, SEEDS, read_json
from experiments.pricing_simulator import KernelDemandSimulator, ProductSurface, _silverman

OUT = ROOT / 'output/report_revision_support/m5_price_behavior'
SIMULATORS = ('gaussian', 'lag_0.75')
METHODS = ('arimax_grid', 'fixed_upper', 'song_ppo_feedback')


def read_items(store):
    scope = read_json(DEFAULT_OUTPUT / 'pricing/scope.json')
    roster = {key for key in scope['series'] if key.rsplit('@', 1)[1] == store}
    states = read_json(DEFAULT_OUTPUT / 'arimax' / f'{store}.json')['states']
    panel = pd.read_csv(DEFAULT_OUTPUT / 'data/m5' / f'{store}_weekly.csv.gz', parse_dates=['week'])
    for key, group in panel.loc[panel.sku.isin(roster)].groupby('sku'):
        group = group.sort_values('week')
        train = group.loc[group.split.eq('train') & group.observed_sales.astype(bool)]
        p = train.price.to_numpy(dtype=float)
        q = train.qty.to_numpy(dtype=float)
        lp = np.log(p)
        w = train.week.dt.isocalendar().week.to_numpy(dtype=int)
        e = train.event_days.to_numpy(dtype=float)
        s = train.snap_days.to_numpy(dtype=float)
        band = _silverman(lp)
        distance = np.abs(w[:, None] - w)
        distance = np.minimum(distance, 52 - distance)
        weights = np.exp(-.5 * ((lp[:, None] - lp) / band)**2)
        weights *= .15 + .85 * np.exp(-.5 * (distance/13)**2)
        weights *= .2 + .8 * np.exp(-.5 * ((e[:, None] - e)/2)**2)
        weights *= .2 + .8 * np.exp(-.5 * ((s[:, None] - s)/2)**2)
        np.fill_diagonal(weights, 0.)
        total = weights.sum(axis=1)
        fitted = np.divide(weights @ q, total, out=np.zeros(len(q)), where=total >= 1e-10)
        base = ProductSurface(lp, q, w, e, s, float(p.min()), float(p.max()), band, 0., len(np.unique(p)))
        sim = KernelDemandSimulator()
        for i in np.flatnonzero(total < 1e-10):
            fitted[i] = sim._predict(base, p[i], w[i], {'event_days': e[i], 'snap_days': s[i]}, exclude_index=int(i))
        sd = float(np.clip(np.std(np.log1p(q) - np.log1p(fitted), ddof=1), .05, 1.25))
        surface = ProductSurface(lp, q, w, e, s, base.price_min, base.price_max, band, sd, base.price_levels)
        yield SimpleNamespace(sku=key, qty=group.qty.to_numpy(dtype=float), prices=group.price.to_numpy(dtype=float),
                              event=group.event_days.to_numpy(dtype=float), snap=group.snap_days.to_numpy(dtype=float),
                              dates=tuple(group.week), validation_start=int(group.split.eq('train').sum()),
                              test_start=int(group.split.ne('test').sum()), state=states[key]), surface


def kernel_matrix(surface, prices, dates, event, snap):
    distance = np.abs(surface.week_numbers - dates[:, None])
    distance = np.minimum(distance, 52 - distance)
    context = .15 + .85 * np.exp(-.5 * (distance / 13) ** 2)
    context *= .2 + .8 * np.exp(-.5 * ((surface.event_days - event[:, None]) / 2) ** 2)
    context *= .2 + .8 * np.exp(-.5 * ((surface.snap_days - snap[:, None]) / 2) ** 2)
    price_distance = np.abs(np.log(prices[:, None]) - surface.log_prices) / surface.bandwidth_log_price
    weight = np.exp(-.5 * price_distance ** 2)
    denominator = context @ weight.T
    numerator = context @ (weight * surface.quantities).T
    nearest = np.argsort(price_distance, axis=1)[:, :3]
    fallback = surface.quantities[nearest].mean(axis=1)
    return np.divide(numerator, denominator, out=np.broadcast_to(fallback, numerator.shape).copy(),
                     where=denominator >= 1e-10)


def fixed_rollouts(item, surface, start, prices, noise):
    horizon = 20
    stop = start + horizon
    assert start >= 12 and stop <= len(item.dates)
    calendar = np.array([d.isocalendar().week for d in item.dates[start:stop]])
    last_price = item.prices[start-1]
    base = kernel_matrix(surface, np.r_[prices, last_price], calendar,
                         item.event[start:stop], item.snap[start:stop])
    mean, initial_reference = base[:, :-1], base[0, -1]
    gaussian = (noise[:, :, None] * mean).sum(axis=1) * prices
    last_qty = item.qty[start-1]
    lag = np.zeros((len(noise), len(prices)))
    for t, row in enumerate(mean):
        reference = initial_reference if t == 0 else row
        ratio = np.clip(row / np.maximum(reference, 1e-8), .5, 2)
        qty = np.where(reference > 1e-8, .25 * row + .75 * last_qty * ratio, row)
        last_qty = qty * noise[:, t, None]
        lag += last_qty
    return gaussian, lag * prices


def controls(item, surface):
    prices = np.linspace(surface.price_min, surface.price_max, 41)
    validation = fixed_rollouts(item, surface, item.validation_start, prices, np.ones((1, 20)))
    best = [int(np.argmax(v[0])) for v in validation]
    key_seed = int.from_bytes(hashlib.sha256(item.sku.encode()).digest()[:4], 'little')
    standard = np.stack([np.random.default_rng(np.random.SeedSequence([seed, key_seed, 0]))
                         .standard_normal(20) for seed in SEEDS])
    sd = surface.residual_log_sd
    test = fixed_rollouts(item, surface, item.test_start, prices, np.exp(sd * standard - .5 * sd ** 2))
    return [(sim, item.sku, seed, item.state['params'][1], prices[index], scores[i, 0],
             scores[i, index], scores[i, -1])
            for sim, index, scores in zip(SIMULATORS, best, test)
            for i, seed in enumerate(SEEDS)]


def audit_store(store):
    if store:
        rows = [record for item, surface in read_items(store) for record in controls(item, surface)]
        result = pd.DataFrame(rows, columns=['simulator', 'sku', 'seed', 'beta', 'validation_price',
                                              'fixed_lower', 'fixed_validation', 'upper_replay'])
        roster = set(result.sku)
        logs = []
        for sim in SIMULATORS:
            for seed in SEEDS:
                path = DEFAULT_OUTPUT / 'pricing' / f'seed_{seed}' / 'decisions' / f'{store}_{sim}.csv.gz'
                frame = pd.read_csv(path, usecols=['sku', 'week', 'method', 'price', 'previous_price',
                                                   'train_price_min', 'train_price_max', 'revenue'])
                frame = frame.loc[frame.method.isin(METHODS)].copy()
                assert set(frame.sku) == roster and len(frame) == len(roster)*20*len(METHODS)
                assert not frame.duplicated(['sku', 'week', 'method']).any()
                panel = frame.pivot(index=['sku', 'week'], columns='method', values='revenue')
                assert panel.notna().all().all() and panel.groupby(level=0).size().eq(20).all()
                grid = frame.loc[frame.method.eq('arimax_grid')].sort_values(['sku', 'week']).copy()
                for bound in ('min', 'max'):
                    grid[bound] = np.isclose(grid.price, grid[f'train_price_{bound}'], atol=1e-8, rtol=0)
                assert not (grid['min'] & grid['max']).any()
                delta = grid.groupby('sku').price.diff().abs()
                assert np.allclose(delta.dropna(), (grid.price-grid.previous_price).abs()[delta.notna()],
                                   atol=1e-8, rtol=0)
                grid['change'] = delta.gt(1e-8)
                stat = grid.groupby('sku').agg(lower=('min', 'sum'), upper=('max', 'sum'),
                                               changes=('change', 'sum'), low=('price', 'min'),
                                               high=('price', 'max'))
                stat['amplitude_usd'] = stat.pop('high') - stat.pop('low')
                joint = stat.join(panel.groupby(level=0).sum()).reset_index()
                logs.append(joint.assign(simulator=sim, seed=seed))
        out = result.merge(pd.concat(logs), on=['simulator', 'seed', 'sku'], validate='one_to_one')
        assert len(out) == len(result)
        assert np.allclose(out.upper_replay, out.fixed_upper, atol=1e-7, rtol=1e-10)
        out['store'] = store
        print(f'{store}: {len(roster)} chuỗi, khớp doanh thu cận trên với log', flush=True)
        return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    scope = read_json(DEFAULT_OUTPUT / 'pricing/scope.json')
    stores = sorted({sku.rsplit('@', 1)[1] for sku in scope['series']})
    with ProcessPoolExecutor(max_workers=4) as pool:
        frame = pd.concat(pool.map(audit_store, stores), ignore_index=True)
    assert set(frame.sku) == set(scope['series'])
    assert len(frame) == scope['series_count'] * len(SEEDS) * len(SIMULATORS)
    old = pd.read_csv(DEFAULT_OUTPUT / 'pricing/runs.csv').set_index(['simulator', 'seed', 'method'])
    revenue_cols = [*METHODS, 'fixed_lower', 'fixed_validation']
    revenue = frame.groupby(['simulator', 'seed'])[revenue_cols].sum()
    for method in METHODS:
        assert np.allclose(revenue[method], old.xs(method, level='method').revenue.reindex(revenue.index))
    for method in revenue_cols[1:]:
        revenue[f'uplift_vs_{method}'] = 100 * (revenue.arimax_grid / revenue[method] - 1)
    frame['beta_group'] = np.where(frame.beta > 0, 'positive', np.where(frame.beta < 0, 'negative', 'zero'))
    summary = frame.groupby(['simulator', 'beta_group']).agg(
        series=('sku', 'nunique'), lower=('lower', 'mean'), upper=('upper', 'mean'),
        changes=('changes', 'mean'), fixed=('changes', lambda s: s.eq(0).mean()),
        small_range=('amplitude_usd', lambda s: s.lt(.01).mean()),
        grid=('arimax_grid', 'sum'), upper_revenue=('fixed_upper', 'sum'),
        validation_revenue=('fixed_validation', 'sum'))
    frame.to_csv(OUT / 'series_seed.csv.gz', index=False)
    revenue.to_csv(OUT / 'revenue_by_seed.csv')
    summary.to_csv(OUT / 'behavior_by_beta.csv')
    print(summary.to_string(), flush=True)
    print(revenue.groupby(level=0).mean().to_string(), flush=True)


if __name__ == '__main__':
    main()
