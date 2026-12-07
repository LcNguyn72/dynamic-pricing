from __future__ import annotations

import argparse
import importlib.metadata
import json
import platform
from pathlib import Path

import numpy as np
import pandas as pd

from .data import (ROOT, DEFAULT_SOURCE, clean_daily, prepare_frames, protocol,
                   metrics, digest, write_json, assert_identity)
from .models import neural_unit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT/'experiments/artifacts/lazada_activation_ablation')
    parser.add_argument('--source', type=Path, default=DEFAULT_SOURCE)
    parser.add_argument('--prepare-only', action='store_true')
    args = parser.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    cfg = protocol()
    rates = {'lstm': 0.0003, 'transformer': 0.001}
    sources = [Path(__file__), Path(__file__).with_name('models.py'),
               Path(__file__).with_name('data.py'), Path(__file__).with_name('protocol.json'),
               Path(__file__).with_name('requirements-ablation.txt'),
               ROOT/'experiments/forecast_torch.py']
    identity = {'daily_sha256': digest(args.source), 'protocol': cfg,
                'learning_rates': rates, 'selection': 'fixed_from_report_before_ablation',
                'activations': ['softplus', 'linear'], 'device': 'cpu',
                'source_hashes': {str(p.relative_to(ROOT)): digest(p) for p in sources},
                'environment': {'python': platform.python_version(), 'packages': {
                    p: importlib.metadata.version(p) for p in ['numpy', 'pandas', 'torch']}}}
    saved_path = out/'manifest.json'
    if saved_path.exists():
        saved = json.loads(saved_path.read_text())
        assert_identity(saved['identity'], identity)
        for name, expected in saved['data_hashes'].items():
            if digest(out/name) != expected:
                raise ValueError(f'Frozen data changed: {name}')
    else:
        (out/'input_daily.csv').write_bytes(args.source.read_bytes())
        if digest(out/'input_daily.csv') != identity['daily_sha256']:
            raise ValueError('Source changed while freezing')
        panel, rows, scalers, audit = prepare_frames(clean_daily(
            pd.read_csv(out/'input_daily.csv', dtype={'id': str}, encoding='utf-8-sig')))
        panel.to_csv(out/'panel.csv', index=False)
        rows.to_csv(out/'windows.csv', index=False)
        write_json(out/'scalers.json', scalers)
        pd.DataFrame(audit.pop('eligibility')).to_csv(out/'sku_eligibility.csv', index=False)
        for path in sources:
            target = out/'source_snapshot'/path.relative_to(ROOT)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(path.read_bytes())
        saved = {'identity': identity, 'audit': audit, 'data_hashes': {
            name: digest(out/name) for name in ['input_daily.csv', 'panel.csv', 'windows.csv',
                                               'scalers.json', 'sku_eligibility.csv']}}
        write_json(saved_path, saved)
    rows = pd.read_csv(out/'windows.csv', dtype={'sku': str}, parse_dates=['date'])
    scalers = json.loads((out/'scalers.json').read_text())
    audit = saved['audit']
    zero = {}
    for split, part in rows.groupby('split'):
        zero[split] = {**metrics(part.qty.to_numpy(), np.zeros(len(part))),
                       'skus': int(part.sku.nunique()), 'zero_fraction': float(part.qty.eq(0).mean())}
    test = zero['test']
    reference = {'n': 489, 'skus': 136, 'mae_rounded': 0.286, 'rmse_rounded': 0.814}
    match = (test['n'] == reference['n'] and test['skus'] == reference['skus']
             and round(test['mae'], 3) == reference['mae_rounded']
             and round(test['rmse'], 3) == reference['rmse_rounded'])
    write_json(out/'data_check.json', {'audit': audit, 'zero_baseline': zero,
               'report_reference': reference, 'matches_report_counts_and_rounded_zero_metrics': match,
               'historical_test_key_identity_verified': False,
               'interpretation': 'New paired rerun on the frozen available data; historical per-row keys unavailable.'})
    print(json.dumps({'audit': audit, 'zero_test': test, 'report_counts_and_zero_metrics_match': match}, indent=2), flush=True)
    if args.prepare_only:
        return
    predictions = out/'predictions'
    predictions.mkdir(exist_ok=True)
    scores = []
    for activation in identity['activations']:
        for architecture, lr in rates.items():
            for seed in cfg['seeds']:
                print(f'[ablation] {activation} {architecture} seed={seed}', flush=True)
                result = neural_unit(rows, scalers, audit['split_day_counts']['train'],
                    architecture, seed, lr, out/activation/architecture/f'seed_{seed}',
                    device='cpu', output_activation=activation)
                frame = rows[['sku', 'date', 'split', 'qty', 'price']].copy()
                frame['predicted_qty'] = result['prediction']
                frame = frame.loc[frame.split.isin(['validation', 'test'])]
                if not np.isfinite(frame.predicted_qty).all() or frame.predicted_qty.lt(0).any():
                    raise ValueError('Invalid predictions')
                frame.to_csv(predictions/f'{activation}_{architecture}_seed_{seed}.csv', index=False)
                for split, group in frame.groupby('split'):
                    scores.append({'activation': activation, 'architecture': architecture,
                        'seed': seed, 'split': split, 'lr': lr, 'best_epoch': result['best_epoch'],
                        'epochs': result['epochs'], 'training_seconds': result['training_seconds'],
                        **metrics(group.qty.to_numpy(), group.predicted_qty.to_numpy())})
                pd.DataFrame(scores).to_csv(out/'metrics_per_seed.csv', index=False)
    score = pd.DataFrame(scores)
    summary = []
    for (activation, architecture, split), group in score.groupby(['activation', 'architecture', 'split']):
        record = {'activation': activation, 'architecture': architecture, 'split': split,
                  'runs': len(group), 'n': int(group.n.iloc[0])}
        for name in ['mae', 'rmse', 'wape_pct', 'r2', 'bias']:
            record[name+'_mean'] = float(group[name].mean())
            record[name+'_sample_std'] = float(group[name].std(ddof=1))
        summary.append(record)
    pd.DataFrame(summary).to_csv(out/'metrics_summary.csv', index=False)
    # Reload serialized predictions to verify exact common keys and raw labels.
    files = list(predictions.glob('*.csv'))
    if len(files) != 20 or len(score) != 40:
        raise ValueError('Missing activation/architecture/seed coverage')
    for path in files:
        frame = pd.read_csv(path, dtype={'sku': str}, parse_dates=['date'])
        expected = rows.loc[rows.split.isin(['validation', 'test'])]
        if frame.duplicated(['sku', 'date']).any() or set(zip(frame.sku, frame.date)) != set(zip(expected.sku, expected.date)):
            raise ValueError(f'Evaluation keys differ: {path}')
        joined = frame.merge(expected, on=['sku', 'date'], validate='one_to_one', suffixes=('_pred', '_raw'))
        for col in ['qty', 'price']:
            np.testing.assert_allclose(joined[col+'_pred'], joined[col+'_raw'], rtol=1e-12, atol=0)
        if not (joined.split_pred == joined.split_raw).all():
            raise ValueError('Split changed')
    for name, expected_hash in saved['data_hashes'].items():
        if digest(out/name) != expected_hash:
            raise ValueError(f'Data changed during training: {name}')
    write_json(out/'verification.json', {'passed': True, 'neural_runs': 20,
        'same_keys_labels_prices_and_splits': True, 'train_only_scalers': True,
        'selection': identity['selection'], 'report_counts_and_zero_metrics_match': match,
        'historical_test_key_identity_verified': False})
    print(pd.DataFrame(summary).query("split == 'test'").to_string(index=False), flush=True)


if __name__ == '__main__':
    main()
