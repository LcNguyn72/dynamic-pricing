"""Coverage and deliberately labelled post-hoc sanity checks."""
from pathlib import Path
import pandas as pd
import numpy as np
from .data import metrics,write_json


def analyze(output):
    output=Path(output)
    panel=pd.read_csv(output/'panel.csv',dtype={'sku':str},parse_dates=['date'])
    rows=pd.read_csv(output/'windows.csv',dtype={'sku':str},parse_dates=['date'])
    manifest=pd.read_json(output/'manifest.json',typ='series')
    audit=manifest['audit']
    dates=pd.date_range(audit['calendar_start'],audit['calendar_end'])
    coverage=pd.DataFrame({'date':dates})
    coverage['observed_skus']=coverage.date.map(panel.groupby('date').size()).fillna(0).astype(int)
    coverage['eligible_windows']=coverage.date.map(rows.groupby('date').size()).fillna(0).astype(int)
    coverage['split']=np.where(coverage.date<=pd.Timestamp(audit['train_end']),'train',
                              np.where(coverage.date<pd.Timestamp(audit['test_start']),'validation','test'))
    coverage.to_csv(output/'daily_coverage.csv',index=False)
    distributions=[]
    for split,g in rows.groupby('split'):
        distributions.append({'split':split,'rows':len(g),'skus':g.sku.nunique(),
                              'qty_total':float(g.qty.sum()),'zero_fraction':float(g.qty.eq(0).mean()),
                              'qty_mean':float(g.qty.mean()),'qty_max':float(g.qty.max())})
    pd.DataFrame(distributions).to_csv(output/'split_distributions.csv',index=False)
    test=rows.loc[rows.split.eq('test')]
    # Added after inspecting v1. It is an analytical reference, not a newly tuned model.
    sanity={'method':'always_zero','status':'post_hoc_sanity_check_after_v1_not_used_for_tuning',
            'test_zero_fraction':float(test.qty.eq(0).mean()),**metrics(test.qty,np.zeros(len(test)))}
    write_json(output/'sanity_zero_baseline.json',sanity)
    summary=pd.read_csv(output/'metrics_summary.csv');summary=summary.loc[summary.split.eq('test')]
    note=[
        'Lazada daily comparison — exploratory results',
        f'Training {audit["calendar_start"]} through {audit["train_end"]}; validation {audit["validation_start"]} through {audit["validation_end"]}; nominal test {audit["test_start"]} through {audit["calendar_end"]}.',
        f'Common test: {len(test)} rows, {test.sku.nunique()} SKUs, {test.date.nunique()} dates. Zero quantity: {test.qty.eq(0).mean():.2%}.',
        'November 21 has no source observations. November 22 is excluded because its previous seven-calendar-day history is incomplete; other missing rows are also excluded identically for all methods.',
        'All headline errors use original, uncapped quantities and have units items/day. Current-day price is supplied, so this is a conditional forecast, not a pricing intervention evaluation.',
        'ARIMAX and OLS headline scores include explicit mean-seven-day fallback. See native_coverage.csv and the identical 194-row native common subset table for native models.',
        'XGBoost/LSTM/Transformer: mean and sample SD over five seeds. Neural architecture is adapted to daily, short collected data; it is not the original Song model.',
        'Data source has already been inspected in earlier work. The short, sparse test and validation spikes limit generalization claims.',
        'Post-hoc sanity: always-zero predictor has MAE {:.6f}, RMSE {:.6f}. This reference was added after inspecting v1 and was not used to tune any model.'.format(sanity['mae'],sanity['rmse']),
        'Thus the best RMSE among the seven planned methods does not mean best on every metric; always zero has lower MAE than the learned models in this sparse test.',
        '',summary[['method','mae_mean','rmse_mean','mae_log1p_mean','wape_pct_mean','r2_mean','native_fraction']].to_string(index=False)
    ]
    (output/'RESULTS.txt').write_text('\n'.join(note)+'\n',encoding='utf8')
