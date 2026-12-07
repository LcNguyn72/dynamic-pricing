"""Wilcoxon tests for paired absolute forecasting errors on frozen M5 keys."""
from itertools import combinations

import numpy as np
import pandas as pd

from experiments.comparison_v3.common import DEFAULT_OUTPUT, SEEDS, digest, read_json
from experiments.report_m5_wilcoxon import OUT, p_label, signed_rank

METHODS = ['arimax_fallback', 'song_transformer', 'mean_4', 'naive_last']
KEYS = ['sku', 'week']


def read_shard(baseline_path):
    base = pd.read_csv(baseline_path).set_index(KEYS, verify_integrity=True)
    actual = base.qty.to_numpy()
    song = np.zeros(len(base))
    check = []
    for seed in SEEDS:
        file = baseline_path.parents[1] / f'seed_{seed}' / 'predictions' / baseline_path.name
        stamp = read_json(file.with_suffix('.json'))
        assert stamp['file'] == digest(file)
        pred = pd.read_csv(file, usecols=[*KEYS, 'qty', 'prediction']).set_index(KEYS, verify_integrity=True)
        assert len(pred) == len(base) and base.index.isin(pred.index).all()
        pred = pred.reindex(base.index)
        assert np.allclose(pred.qty, actual, rtol=0, atol=1e-8)
        error = abs(pred.prediction.to_numpy()-actual)
        check.append(('song_transformer', seed, error.sum(), np.square(error).sum()))
        song += error / len(SEEDS)
    errors = base.reset_index()[['sku']].assign(song_transformer=song)
    for m in [m for m in METHODS if m != 'song_transformer']:
        error = abs(base[m].to_numpy()-actual)
        errors[m] = error
        check.append((m, -1, error.sum(), np.square(error).sum()))
    assert np.isfinite(errors[METHODS]).all().all()
    errors['store'] = baseline_path.name.removesuffix('_test.csv.gz')
    return errors, check


def main():
    roster = set(read_json(DEFAULT_OUTPUT/'pricing/scope.json')['series'])
    blocks, checks = [], []
    for path in sorted((DEFAULT_OUTPUT/'forecast/m5/baselines').glob('*_test.csv.gz')):
        block, check = read_shard(path)
        blocks.append(block)
        checks.extend(check)
    panel = pd.concat(blocks, ignore_index=True)
    assert len(panel)==1220898 and panel.sku.nunique()==29069
    assert panel.groupby('sku').size().eq(42).all()
    assert len(roster)==18055 and roster <= set(panel.sku)
    assert panel.store.eq(panel.sku.str.rsplit('@', n=1).str[-1]).all()
    check = pd.DataFrame(checks, columns=['method','seed','absolute','squared']).groupby(['method','seed']).sum()
    frozen = pd.read_csv(DEFAULT_OUTPUT/'forecast_metrics.csv')
    published = frozen.query('dataset=="m5" and scope=="all_v2"').set_index(['method','seed']).reindex(check.index)
    assert np.allclose(check.absolute/len(panel), published.mae)
    assert np.allclose(np.sqrt(check.squared/len(panel)), published.rmse)
    result = []
    for scope, sample in [('full', panel), ('pricing',panel.loc[panel.sku.isin(roster)])]:
        for unit in ('sku','store'):
            values = sample.groupby(unit)[METHODS].mean()
            expected = (29069 if scope=='full' else 18055) if unit=='sku' else 10
            assert len(values)==expected
            for a,b in combinations(METHODS,2):
                stats = signed_rank(values[a]-values[b], exact=unit=='store', resolution=1e-6)
                stats['median_mae_delta'] = stats.pop('median_usd')
                result.append(dict(scope=scope,unit=unit,method=a,reference=b,**stats))
    report = pd.DataFrame(result)
    for _, group in report.groupby('unit'):
        order = group.sort_values('log_p')
        adjusted = np.minimum(0,np.maximum.accumulate(order.log_p.to_numpy()+np.log(np.arange(len(order),0,-1))))
        report.loc[order.index,'log_p_holm'] = adjusted
    for field in ('log_p','log_p_holm'):
        report[field.removeprefix('log_')] = report[field].map(p_label)
    report.to_csv(OUT/'wilcoxon_forecast_mae.csv',index=False)
    print(report[['scope','unit','method','reference','n','n_nonzero','median_mae_delta','p','p_holm']].to_string(index=False))


if __name__ == '__main__':
    main()
