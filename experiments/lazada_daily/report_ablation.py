"""Output ablation on the hash-verified 489-row report snapshot, CPU only."""
from __future__ import annotations

import argparse
import importlib.metadata
import json
import math
import platform
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from .data import ROOT, digest, protocol, write_json, assert_identity, clean_daily, prepare_frames, metrics
from .models import neural_unit
from .run import run_lock


DEFAULT_REFERENCE = ROOT/'data/reproduction/training_archive/experiments/artifacts/lazada_daily_v2'
DEFAULT_OUTPUT = ROOT/'experiments/artifacts/lazada_report_ablation_489'
TOLERANCE = .01  # Fixed before reproduction: 1% on validation RMSE or test MAE/RMSE.


def check_frame(frame, rows):
    expected = rows.loc[rows.split.isin(['validation', 'test'])]
    if frame.duplicated(['sku', 'date']).any():
        raise ValueError('Duplicate prediction keys')
    if set(zip(frame.sku, frame.date)) != set(zip(expected.sku, expected.date)):
        raise ValueError('Prediction keys do not match original report')
    joined = frame.merge(expected, on=['sku', 'date'], validate='one_to_one', suffixes=('_pred', '_raw'))
    for col in ['qty', 'price']:
        np.testing.assert_allclose(joined[col+'_pred'], joined[col+'_raw'], rtol=1e-12, atol=0)
    if not joined.split_pred.eq(joined.split_raw).all():
        raise ValueError('Changed split')
    if not np.isfinite(frame.predicted_qty).all() or frame.predicted_qty.lt(0).any():
        raise ValueError('Invalid predicted quantity')


def prepare(reference, output):
    manifest = json.loads((reference/'manifest.json').read_text())
    verification = json.loads((reference/'verification.json').read_text())
    assert_identity(manifest['identity']['protocol'], protocol())
    expected = {**manifest['data_hashes'], **{
        k.replace('\\', '/'): v for k, v in verification['predictions_hashes'].items()}}
    for name, sha in expected.items():
        if digest(reference/name) != sha:
            raise ValueError(f'Original snapshot failed hash check: {name}')
    code = [Path(__file__), Path(__file__).with_name('data.py'), Path(__file__).with_name('models.py'),
            Path(__file__).with_name('run.py'), Path(__file__).with_name('protocol.json'),
            Path(__file__).with_name('requirements-ablation.txt'), ROOT/'experiments/forecast_torch.py']
    identity = {'reference': str(reference.resolve()), 'reference_data_and_predictions': expected,
        'protocol': protocol(), 'cpu_reproduction_relative_tolerance': TOLERANCE,
        'selection': 'original_learning_rates_fixed; no_new_hyperparameter_search',
        'source_hashes': {str(p.relative_to(ROOT)): digest(p) for p in code},
        'environment': {'python': platform.python_version(), 'packages': {
            p: importlib.metadata.version(p) for p in ['numpy', 'pandas', 'torch']}}}
    path = output/'manifest.json'
    if path.exists():
        assert_identity(json.loads(path.read_text())['identity'], identity)
    else:
        for name in expected:
            dest = output/'reference'/name
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(reference/name, dest)
        for name in ['manifest.json', 'verification.json', 'lstm_selection.json', 'transformer_selection.json']:
            shutil.copyfile(reference/name, output/'reference'/name)
        for p in code:
            dest = output/'source_snapshot'/p.relative_to(ROOT)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(p, dest)
        write_json(path, {'identity': identity, 'original_audit': manifest['audit']})
    for name, sha in expected.items():
        if digest(output/'reference'/name) != sha:
            raise ValueError(f'Frozen reference modified: {name}')
    ref = output/'reference'
    rows = pd.read_csv(ref/'windows.csv', dtype={'sku': str}, parse_dates=['date'])
    scalers = json.loads((ref/'scalers.json').read_text())
    _, rebuilt, rebuilt_scalers, audit = prepare_frames(clean_daily(pd.read_csv(
        ref/'input_daily.csv', dtype={'id': str}, encoding='utf-8-sig')))
    pd.testing.assert_frame_equal(rows, rebuilt, check_dtype=False, check_exact=False, rtol=1e-12, atol=1e-12)
    if set(scalers) != set(rebuilt_scalers):
        raise ValueError('Different train-eligible SKUs')
    for sku in scalers:
        for name, value in scalers[sku].items():
            if not math.isclose(value, rebuilt_scalers[sku][name], rel_tol=1e-12, abs_tol=1e-12):
                raise ValueError('Train-only scalers do not reproduce original snapshot')
    test = rows.loc[rows.split.eq('test')]
    assert len(test) == 489 and test.sku.nunique() == 136
    zero = metrics(test.qty.to_numpy(), np.zeros(len(test)))
    assert round(zero['mae'], 3) == .286 and round(zero['rmse'], 3) == .814
    write_json(output/'data_check.json', {'passed': True, 'historical_test_key_identity_verified': True,
        'all_reference_hashes_matched': True, 'rebuilt_windows_and_train_scalers_match': True,
        'test_rows': len(test), 'test_skus': int(test.sku.nunique()), 'zero_baseline': zero,
        'zero_fraction': float(test.qty.eq(0).mean()), 'audit': {k:v for k,v in audit.items() if k!='eligibility'}})
    return rows, scalers, manifest['audit'], identity


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference', type=Path, default=DEFAULT_REFERENCE)
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument('--prepare-only', action='store_true')
    args = parser.parse_args()
    with run_lock(args.output):
        run(args.reference, args.output, args.prepare_only)


def run(reference, output, prepare_only=False):
    rows, scalers, audit, identity = prepare(reference, output)
    print('[data] verified original 489 test rows, 136 SKUs and train-only scalers', flush=True)
    if prepare_only:
        return
    seeds = protocol()['seeds']
    rates = {arch: json.loads((output/'reference'/f'{arch}_selection.json').read_text())['learning_rate']
             for arch in ['lstm', 'transformer']}
    records = []
    pred_dir = output/'predictions'
    pred_dir.mkdir(exist_ok=True)

    def add(frame, cohort, activation, architecture, seed, result=None):
        check_frame(frame, rows)
        path = pred_dir/f'{cohort}_{activation}_{architecture}_seed_{seed}.csv'
        frame.to_csv(path, index=False)
        for split, g in frame.groupby('split'):
            records.append({'cohort': cohort, 'activation': activation, 'architecture': architecture,
                'seed': seed, 'split': split, 'best_epoch': result['best_epoch'] if result else None,
                **metrics(g.qty.to_numpy(), g.predicted_qty.to_numpy())})
        pd.DataFrame(records).to_csv(output/'metrics_per_seed.csv', index=False)

    for arch in rates:
        for seed in seeds:
            frame = pd.read_csv(output/'reference/predictions'/f'{arch}_seed_{seed}.csv',
                                dtype={'sku':str}, parse_dates=['date'])
            add(frame, 'historical_gpu', 'softplus', arch, seed)
    zero = rows.loc[rows.split.isin(['validation', 'test']), ['sku', 'date', 'split', 'qty', 'price']].copy()
    zero['predicted_qty'] = 0.
    add(zero, 'baseline', 'zero', 'always_zero', -1)

    results = {}
    def train(arch, activation, seed):
        key = (arch, activation, seed)
        if key not in results:
            print(f'[train] {arch} {activation} seed={seed}', flush=True)
            result = neural_unit(rows, scalers, audit['split_day_counts']['train'], arch, seed, rates[arch],
                output/'models'/activation/arch/f'seed_{seed}', device='cpu', output_activation=activation)
            frame = rows[['sku', 'date', 'split', 'qty', 'price']].copy()
            frame['predicted_qty'] = result['prediction']
            frame = frame.loc[frame.split.isin(['validation', 'test'])]
            add(frame, 'rerun_cpu', activation, arch, seed, result)
            results[key] = result
        return results[key]

    smoke = []
    for arch in rates:
        result = train(arch, 'softplus', 42)
        original = json.loads((output/'reference'/f'{arch}_selection.json').read_text())
        row = {'architecture': arch, 'original_best_epoch': original['best_epoch'],
               'cpu_best_epoch': result['best_epoch'], 'relative_changes': {}}
        row['relative_changes']['validation_rmse'] = abs(result['validation_rmse']-original['validation_rmse'])/max(abs(original['validation_rmse']), 1e-12)
        for name in ['mae', 'rmse']:
            old = next(r[name] for r in records if r['cohort']=='historical_gpu' and r['architecture']==arch and r['seed']==42 and r['split']=='test')
            new = next(r[name] for r in records if r['cohort']=='rerun_cpu' and r['architecture']==arch and r['seed']==42 and r['split']=='test')
            row['relative_changes']['test_'+name] = abs(new-old)/max(abs(old), 1e-12)
        row['material_difference'] = any(v>TOLERANCE for v in row['relative_changes'].values())
        smoke.append(row)
    paired_cpu = any(row['material_difference'] for row in smoke)
    write_json(output/'reproduction_check.json', {'tolerance': TOLERANCE, 'smoke': smoke,
        'rerun_full_cpu_softplus': paired_cpu,
        'rule': 'If either smoke differs by >1% on validation RMSE or test MAE/RMSE, run all CPU Softplus seeds; no parameter is tuned using this gate.'})
    print(f'[reproduction] full CPU Softplus rerun required: {paired_cpu}', flush=True)
    if paired_cpu:
        for arch in rates:
            for seed in seeds:
                train(arch, 'softplus', seed)
    for arch in rates:
        for seed in seeds:
            train(arch, 'linear', seed)
    primary_softplus = 'rerun_cpu' if paired_cpu else 'historical_gpu'
    summary = []
    score = pd.DataFrame(records)
    for (cohort, activation, arch, split), g in score.groupby(['cohort', 'activation', 'architecture', 'split']):
        item = {'cohort': cohort, 'activation': activation, 'architecture': arch, 'split': split,
            'runs': len(g), 'n': int(g.n.iloc[0]),
            'primary': cohort=='baseline' or activation=='linear' or (activation=='softplus' and cohort==primary_softplus)}
        for name in ['mae', 'rmse', 'wape_pct', 'r2', 'bias']:
            item[name+'_mean'] = float(g[name].mean())
            item[name+'_sample_std'] = float(g[name].std(ddof=1)) if len(g)>1 else None
        summary.append(item)
    pd.DataFrame(summary).to_csv(output/'metrics_summary.csv', index=False)
    expected_runs = 20 if paired_cpu else 12
    if len(results) != expected_runs:
        raise ValueError('Incomplete neural training coverage')
    for path in pred_dir.glob('*.csv'):
        check_frame(pd.read_csv(path, dtype={'sku':str}, parse_dates=['date']), rows)
    for name, sha in identity['reference_data_and_predictions'].items():
        if digest(output/'reference'/name) != sha:
            raise ValueError('Frozen data modified during training')
    write_json(output/'verification.json', {'passed': True, 'neural_runs': len(results),
        'historical_test_key_identity_verified': True, 'test_rows': 489, 'test_skus': 136,
        'same_keys_labels_prices_splits': True, 'train_only_scalers_rebuilt_and_verified': True,
        'reference_hashes_preserved': True, 'linear_seeds_per_architecture': seeds,
        'primary_softplus_cohort': primary_softplus, 'learning_rates_fixed_from_report': rates})
    print(pd.DataFrame(summary).query("split == 'test' and primary").to_string(index=False), flush=True)


if __name__ == '__main__':
    main()
