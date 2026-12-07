"""Scientific contracts for the daily collected-data comparison."""
import tempfile
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
from experiments.lazada_daily.data import clean_daily, prepare_frames, metrics, assert_identity

TEST_TMP=Path(__file__).resolve().parents[1]/'tmp/lazada_daily_tests'
TEST_TMP.mkdir(parents=True,exist_ok=True)


def source_frame(days=42):
    dates=pd.date_range('2026-01-01',periods=days)
    return pd.DataFrame([{'id':sku,'crawl_date':d,'daily_sold':float(i%5),
                          'price':100+i%3} for sku in ['a','b'] for i,d in enumerate(dates)])


class DataContracts(unittest.TestCase):
    def test_calendar_split_and_common_keys(self):
        panel,rows,_,audit=prepare_frames(clean_daily(source_frame()))
        self.assertEqual(audit['split_day_counts'],{'train':29,'validation':6,'test':7})
        self.assertEqual(len(rows.query("split == 'test'")),14)
        self.assertEqual(rows[['sku','date']].duplicated().sum(),0)
        self.assertEqual(panel.date.nunique(),42)

    def test_missing_day_is_not_zero_or_compressed_time(self):
        source=source_frame();source=source.loc[~((source.id=='a')&(source.crawl_date==pd.Timestamp('2026-02-05')))]
        _,rows,_,_=prepare_frames(clean_daily(source))
        affected=rows.loc[(rows.sku=='a')&(rows.date>='2026-02-05')]
        self.assertTrue(affected.empty)
        self.assertEqual(len(rows.query("sku == 'b' and split == 'test'")),7)

    def test_future_target_cannot_change_train_features_or_scalers(self):
        source=source_frame();a=prepare_frames(clean_daily(source))
        source.loc[source.crawl_date>='2026-02-05','daily_sold']=100000
        b=prepare_frames(clean_daily(source))
        self.assertEqual(a[2],b[2])
        pd.testing.assert_frame_equal(a[1].query("split == 'train'").reset_index(drop=True),
                                      b[1].query("split == 'train'").reset_index(drop=True))
        ra=a[1].loc[a[1].sku.eq('a')&a[1].date.eq(pd.Timestamp('2026-02-05'))].iloc[0]
        rb=b[1].loc[b[1].sku.eq('a')&b[1].date.eq(pd.Timestamp('2026-02-05'))].iloc[0]
        self.assertEqual(ra.qty_lag_1,rb.qty_lag_1)
        self.assertNotEqual(ra.qty,rb.qty)

    def test_latest_snapshot_kept_and_unknown_label_never_zero(self):
        source=source_frame(10);dup=source.iloc[[0]].copy();dup['crawl_date']=pd.Timestamp('2026-01-01 12:00');dup['daily_sold']=9
        source=pd.concat([source,dup],ignore_index=True);source.loc[1,'daily_sold']=np.nan
        panel=clean_daily(source)
        self.assertEqual(panel.loc[panel.sku.eq('a')&panel.date.eq(pd.Timestamp('2026-01-01'))].qty.iloc[0],9)
        self.assertTrue(panel.loc[panel.sku.eq('a')&panel.date.eq(pd.Timestamp('2026-01-02'))].empty)

    def test_metrics_keep_raw_outlier_and_zero_denominators(self):
        score=metrics([0,100],[0,0])
        self.assertEqual(score['mae'],50)
        self.assertAlmostEqual(score['rmse'],np.sqrt(5000))
        self.assertEqual(score['wape_pct'],100)
        self.assertIsNone(metrics([0,0],[0,1])['wape_pct'])
        self.assertIsNone(metrics([0,0],[0,1])['r2'])

    def test_resume_identity_rejects_changed_inputs(self):
        assert_identity({'source':'abc'},{'source':'abc'})
        with self.assertRaises(ValueError):assert_identity({'source':'abc'},{'source':'changed'})

    def test_arimax_and_ols_constant_price_use_explicit_fallback(self):
        from experiments.lazada_daily.models import statistical_predictions
        source=source_frame();source['price']=100
        panel,rows,_,_=prepare_frames(clean_daily(source))
        with tempfile.TemporaryDirectory(dir=TEST_TMP) as dest:
            out=statistical_predictions(panel,rows,Path(dest))
        for method in ['ols_fallback','arimax_fallback']:
            p=out[method]
            self.assertTrue((~p.native_model).all())
            np.testing.assert_allclose(p.predicted_qty,rows[[f'qty_lag_{i}' for i in range(1,8)]].mean(axis=1))

    def test_neural_epoch_resume_matches_uninterrupted_cpu_run(self):
        from experiments.lazada_daily.models import neural_unit
        panel,rows,scalers,audit=prepare_frames(clean_daily(source_frame()))
        settings=dict(protocol_neural={'max_epochs':3,'min_epochs':3,'patience':5,'batch_size':16,
                                      'hidden_dim':4,'transformer_dim':8,'transformer_layers':1,
                                      'transformer_heads':2,'dropout':0.1,'sku_embedding_dim':2})
        with tempfile.TemporaryDirectory(dir=TEST_TMP) as first,tempfile.TemporaryDirectory(dir=TEST_TMP) as second:
            args=(rows,scalers,29,'lstm',42,0.001)
            expected=neural_unit(*args,Path(first),'cpu',**settings)
            with self.assertRaisesRegex(InterruptedError,'test interruption'):
                neural_unit(*args,Path(second),'cpu',stop_after_epoch=1,**settings)
            resumed=neural_unit(*args,Path(second),'cpu',**settings)
            self.assertEqual([v['epoch'] for v in resumed['history']],[1,2,3])
            np.testing.assert_allclose(resumed['prediction'],expected['prediction'],rtol=0,atol=0)

    def test_interrupt_at_early_stopping_boundary_does_not_add_epoch(self):
        from experiments.lazada_daily.models import neural_unit
        _,rows,scalers,_=prepare_frames(clean_daily(source_frame()))
        cfg={'max_epochs':4,'min_epochs':2,'patience':1,'batch_size':32,'hidden_dim':4,
             'transformer_dim':8,'transformer_layers':1,'transformer_heads':2,
             'dropout':0.1,'sku_embedding_dim':2}
        with tempfile.TemporaryDirectory(dir=TEST_TMP) as first,tempfile.TemporaryDirectory(dir=TEST_TMP) as second:
            args=(rows,scalers,29,'lstm',42,0.0)
            expected=neural_unit(*args,Path(first),'cpu',protocol_neural=cfg)
            self.assertEqual(len(expected['history']),2)
            with self.assertRaises(InterruptedError):
                neural_unit(*args,Path(second),'cpu',protocol_neural=cfg,stop_after_epoch=2)
            resumed=neural_unit(*args,Path(second),'cpu',protocol_neural=cfg)
            self.assertEqual(len(resumed['history']),2)
            np.testing.assert_allclose(resumed['prediction'],expected['prediction'],rtol=0,atol=0)


if __name__=='__main__':unittest.main()
