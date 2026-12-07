"""Read-only audit of restored research artifacts; writes small evidence files."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    result = hashlib.sha256()
    with path.open('rb') as handle:
        for part in iter(lambda: handle.read(1024*1024), b''):
            result.update(part)
    return result.hexdigest()


def read(path):
    return json.loads(path.read_text('utf8'))


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf8')


def scaler_check(panel, scalers, dataset):
    train = panel.loc[panel.split.eq('train') & panel.observed_sales]
    max_relative = 0.
    for sku, g in train.groupby('sku', sort=False):
        saved = scalers[sku]
        if len(g) != saved['n_observed_train']:
            raise ValueError(f'Observed train count differs: {sku}')
        for field in ['qty', 'price']:
            values = g[field].astype('float32') if dataset=='m5' and field=='qty' else g[field]
            mean = float(values.mean())
            sd = float(values.std(ddof=0))
            sd = sd if np.isfinite(sd) and sd>max(1e-8, abs(mean)*1e-8) else 1.
            for name, value in [(field+'_mean', mean), (field+'_std', sd)]:
                expected = saved[name]
                max_relative = max(max_relative, abs(value-expected)/max(abs(expected), 1e-8))
                if not math.isclose(value, expected, rel_tol=2e-6, abs_tol=1e-7):
                    raise ValueError(f'Train-only scaler mismatch: {sku}/{name}: {value} != {expected}')
    return {'series': len(scalers), 'passed': True, 'max_relative_difference': max_relative,
            'relative_tolerance': 2e-6, 'absolute_tolerance': 1e-7}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, default=ROOT/'data/reproduction/training_archive')
    parser.add_argument('--output', type=Path, default=ROOT/'output/report_revision_support/revision_20261206')
    args = parser.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    c = args.archive/'experiments/artifacts/comparison_v3'
    scope = read(c/'pricing/scope.json')
    complete = read(c/'pricing/complete.json')
    assert sha(c/'pricing/scope.json') == complete['scope_sha256']
    assert sha(c/'pricing/runs.csv') == complete['runs_sha256']
    source_manifest = read(c/'source_manifest.json')
    source_checks = {}
    # Verify the archived source before attributing behavior to it.
    for name in ['experiments/comparison_v3/pricing_models.py', 'experiments/comparison_v3/data.py',
                 'experiments/comparison_v3/forecast.py', 'experiments/comparison_v3/forecast_full.py',
                 'experiments/song_forecast.py', 'experiments/forecast_torch.py',
                 'experiments/forecast_benchmark.py', 'experiments/data.py', 'experiments/m5.py',
                 'experiments/phase5_data.py', 'final_system/pipeline/uci_panel.py']:
        expected = source_manifest[name.replace('/', '\\')]
        source_checks[name] = sha(c/'source_snapshot'/name) == expected
    assert all(source_checks.values())
    fit = set()
    exclusion_rows = []
    counts = []
    scaler_results = []
    feature_results = []
    for dataset in ['m5', 'uci']:
        directory = c/'data'/dataset
        shards = sorted(p.stem for p in directory.glob('*.json') if not p.name.endswith('_scalers.json'))
        for shard in shards:
            print(f'[audit] {dataset}/{shard}', flush=True)
            metadata = read(directory/f'{shard}.json')
            for name in [f'{shard}_weekly.csv.gz', f'{shard}_scalers.json', f'{shard}_train_current.npy']:
                assert sha(directory/name) == metadata['files'][name]
            panel = pd.read_csv(directory/f'{shard}_weekly.csv.gz', dtype={'sku':str}, parse_dates=['week'])
            scalers = read(directory/f'{shard}_scalers.json')
            scaler_results.append({'dataset':dataset, 'shard':shard, **scaler_check(panel, scalers, dataset)})
            current = np.load(directory/f'{shard}_train_current.npy', mmap_mode='r', allow_pickle=False)
            assert current.shape[1] == 8
            feature_results.append({'dataset':dataset, 'shard':shard, 'training_rows':len(current),
                'current_dimensions':current.shape[1], 'history_dimensions':9,
                'nonzero_event_rows':int(np.count_nonzero(current[:,5])),
                'nonzero_snap_rows':int(np.count_nonzero(current[:,6])),
                'nonzero_promotion_rows':int(np.count_nonzero(current[:,7]))})
            del current
            if dataset != 'm5':
                continue
            state = read(c/'arimax'/f'{shard}.json')
            assert state['identity']['data'] == sha(directory/f'{shard}.json')
            valid = {sku for sku, model in state['states'].items() if model is not None}
            fit.update(valid)
            removed = [x for x in scope['excluded_context'] if x['sku'].endswith('@'+shard)]
            for item in removed:
                g = panel.loc[panel.sku.eq(item['sku'])].sort_values('week')
                prices = g.price.to_numpy(dtype=float)
                n_train = int(g.split.eq('train').sum())
                starts = [i for i in range(12,n_train-20+1)
                          if np.isfinite(prices[i-12:i]).all() and (prices[i-12:i]>0).all()]
                assert item['reason']=='no_train_episode_with_12_past_weeks' and not starts
                exclusion_rows.append({**item, 'store':shard, 'arimax_fit':item['sku'] in valid,
                    'n_train_weeks':n_train, 'eligible_episode_starts':len(starts),
                    'price_history_weeks_required':12, 'episode_weeks_required':20,
                    'independently_recomputed':True})
            kept = [s for s in scope['series'] if s.endswith('@'+shard)]
            counts.append({'store':shard, 'arimax_fit':len(valid), 'pricing_eligible':len(kept), 'excluded':len(removed)})
    roster = set(scope['series'])
    excluded = {x['sku'] for x in scope['excluded_context']}
    assert len(fit)==18246 and len(roster)==18055 and len(excluded)==191
    assert fit == roster|excluded and not roster&excluded
    assert len(exclusion_rows)==191 and all(x['arimax_fit'] for x in exclusion_rows)
    pd.DataFrame(exclusion_rows).sort_values(['store','sku']).to_csv(out/'m5_191_excluded_series.csv', index=False)
    pd.DataFrame(counts).to_csv(out/'m5_scope_by_store.csv', index=False)
    write(out/'m5_scope_verification.json', {'passed':True, 'arimax_fit':len(fit),
        'pricing_eligible':len(roster), 'excluded':len(excluded), 'exact_disjoint_partition':True,
        'all_191_filter_failures_recomputed_from_weekly_panels':True,
        'reason_counts':dict(Counter(x['reason'] for x in exclusion_rows)),
        'scope_and_runs_match_original_complete_hashes':True,
        'archived_source_hashes_match':source_checks,
        'sources':{'scope':str(c/'pricing/scope.json'), 'arimax':str(c/'arimax'),
                   'weekly':str(c/'data/m5')}})
    write(out/'train_only_scaler_verification.json', {'passed':True, 'series_total':sum(x['series'] for x in scaler_results),
        'note':'Recomputed from observed Train weeks only; M5 quantity retains original float32 reduction.', 'shards':scaler_results})
    pd.DataFrame(feature_results).to_csv(out/'transformer_feature_channels.csv', index=False)
    print('[audit] passed: exact 18246 = 18055 + 191; all exclusion reasons independently reproduced', flush=True)


if __name__ == '__main__':
    main()
