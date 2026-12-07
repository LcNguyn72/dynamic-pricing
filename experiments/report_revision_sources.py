"""Collect source excerpts, OLS provenance and price-support evidence without fitting models."""
from pathlib import Path
import argparse
import json

import numpy as np
import pandas as pd

from .report_revision_audit import ROOT, read, sha, write


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, default=ROOT/'data/reproduction/training_archive')
    parser.add_argument('--ols-inputs', type=Path, default=ROOT/'data/reproduction/ols_3day')
    parser.add_argument('--output', type=Path, default=ROOT/'output/report_revision_support/revision_20261206')
    args = parser.parse_args()
    archive = args.archive
    c = archive/'experiments/artifacts/comparison_v3'
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    original = read(args.ols_inputs/'lazada_audit.json')
    old_prediction = pd.read_csv(args.ols_inputs/'lazada_predictions_and_baselines.csv', dtype={'sku':str})
    old_mae = float(np.abs(old_prediction.predicted_qty-old_prediction.qty).mean())
    old_rmse = float(np.sqrt(np.square(old_prediction.predicted_qty-old_prediction.qty).mean()))
    assert len(old_prediction)==172 and old_prediction.sku.nunique()==58
    np.testing.assert_allclose([old_mae,old_rmse], [original['scores']['provided_ols']['mae'], original['scores']['provided_ols']['rmse']], rtol=1e-12)
    source = archive/'final_system/runtime/source_runs/lazada/20261127T081012978950Z-lazada'
    manifest = read(source/'manifest.json')
    files = {name:sha(source/name)==value for name,value in manifest['files'].items()}
    assert all(files.values())
    new_metrics = read(source/'metrics.json')
    new_prediction = pd.read_csv(source/'test_predictions.csv', dtype={'sku':str})
    assert len(new_prediction)==181
    new_rmse = float(np.sqrt(np.square(new_prediction.predicted_qty-new_prediction.qty_raw).mean()))
    np.testing.assert_allclose(new_rmse,new_metrics['test_rmse_qty'],rtol=1e-12)
    write(out/'ols_provenance_check.json', {'passed':True,
        'original_report':{'rows':172, 'skus':58, 'mae':old_mae,'rmse':old_rmse,
            'original_model_available':False, 'original_run_snapshot_available':False,
            'training_protocol_for_these_predictions_verified':False,
            'saved_audit':str(args.ols_inputs/'lazada_audit.json')},
        'restored_different_run':{'path':str(source),'rows':len(new_prediction), 'skus':int(new_prediction.sku.nunique()),
            'metrics':new_metrics,'file_hashes_match_manifest':files,
            'model_type':read(source/'model.json')['model_type']},
        'decision':'Keep original scores in Section 6.7.1 as a delivered-output diagnostic, separate from the trained-model comparison in Section 6.7.2; do not attribute the restored 181-row model protocol to the 172-row report.'})

    source_manifest = read(c/'source_manifest.json')
    requests = {
        'initial_neural_scalers_and_refit':('experiments/forecast_torch.py',[
            'scalers = manifest["scalers"]','tr_y = np.log1p', 'fit_y = np.concatenate',
            'test_pred = np.expm1', 'fit_h = np.concatenate']),
        'initial_xgboost_refit':('experiments/forecast_benchmark.py',[
            'combined = pd.concat([train, val]', 'x_fit = _tabular_features(combined, skus, scalers',
            '"fit_scope_for_test": "train+validation"']),
        'initial_train_only_scaler_computation':('experiments/data.py',[
            'train_observed =','qty_mean = float(train_observed', 'Per-SKU population z-score from observed train weeks only']),
        'song_constant_channels_and_price':('experiments/song_forecast.py',[
            '"event_days", "snap_days", "promotion_flag"', 'return np.zeros',
            'history[:, position, 6]', 'history[:, position, 7]', 'history[:, position, 8]',
            '(prices - p_mean) / p_std']),
        'expanded_train_only_uci':('experiments/comparison_v3/forecast.py',[
            "_tensor_shard(output,dataset,shard,'train'", "'fit_scope':'train_only'"]),
        'expanded_train_only_m5':('experiments/comparison_v3/forecast_full.py',[
            "_tensor_shard(output,dataset,shard,'train'", "'fit_scope':'train_only'"]),
        'm5_eligibility':('experiments/comparison_v3/pricing_models.py',[
            'starts=np.array', 'no_train_episode_with_12_past_weeks']),
        'uci_training_sku_selection':('final_system/pipeline/uci_panel.py',[
            'train_observed =','qty_mean = float(train_observed','n_observed_train']),
        'm5_training_scalers_and_selection':('experiments/m5.py',[
            'training_counts =','group["split"].eq("train")','q_mean, q_std ='])}
    reviews = {}
    for label,(name,needles) in requests.items():
        path = c/'source_snapshot'/name
        assert sha(path)==source_manifest[name.replace('/','\\')]
        lines = path.read_text().splitlines()
        matches = [{'line':i+1,'text':line.strip()} for i,line in enumerate(lines) if any(n in line for n in needles)]
        assert matches, f'Missing source excerpts for {label}'
        reviews[label] = {'path':str(path),'sha256_verified':True,'excerpts':matches}
    write(out/'source_review.json', {'passed':True,'sources':reviews,
        'interpretation':{
            'initial_refit':'The archived implementation reuses train-fitted scalers; only weights are refit on Train+Validation.',
            'not_a_test_leak_by_itself':'Refitting weights on Train+Validation after selection does not imply use of Test labels.',
            'historical_run_limit':'Original initial-study checkpoints/predictions are absent; source review describes the saved implementation, not an exact replay of the huge-error runs.',
            'expanded':'UCI and M5 update weights on Train batches only; separately verified scalers on all 32456 series.',
            'price_clipping':'No price-input clipping was added to the activation ablation; raw historical target prices remain fixed.',
            'feature_comparison':'Song UCI/M5 and the daily Lazada networks are different architectures and feature contracts.'}})

    directory = c/'data/uci'
    weekly = pd.read_csv(directory/'uci_weekly.csv.gz', dtype={'sku':str}, parse_dates=['week'])
    scalers = read(directory/'uci_scalers.json')
    test = pd.read_csv(directory/'uci_test_rows.csv.gz', dtype={'sku':str}, parse_dates=['week'])
    bounds = weekly.loc[weekly.split.eq('train') & weekly.observed_sales].groupby('sku').price.agg(['min','max'])
    test = test.join(bounds,on='sku')
    test['price_z'] = [(p-scalers[k]['price_mean'])/scalers[k]['price_std'] for k,p in zip(test.sku,test.price)]
    test['outside_train_price_support'] = test.price.lt(test['min'])|test.price.gt(test['max'])
    test[['sku','week','price','min','max','price_z','outside_train_price_support']].to_csv(out/'uci_test_price_support.csv', index=False)
    top = test.reindex(test.price_z.abs().sort_values(ascending=False).index).head(5)
    write(out/'uci_test_price_support.json', {'test_rows':len(test),
        'outside_train_price_support_rows':int(test.outside_train_price_support.sum()),
        'max_abs_price_z':float(test.price_z.abs().max()),
        'largest_abs_z_rows':top[['sku','week','price','min','max','price_z']].assign(week=lambda d:d.week.astype(str)).to_dict('records'),
        'interpretation':'Input diagnostic on frozen test keys; no old neural checkpoints are available to establish the contribution of a particular price observation to the initial-study huge errors.'})
    print('[sources] verified old/new OLS distinction, archived code excerpts, and UCI test price support',flush=True)


if __name__ == '__main__':
    main()
