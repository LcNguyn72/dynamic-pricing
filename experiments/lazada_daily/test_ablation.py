"""Regression checks for signed standardized targets and paired evaluation."""
import unittest

import torch
import pandas as pd

from experiments.forecast_torch import SequenceForecaster
from experiments.lazada_daily.data import clean_daily, prepare_frames
from experiments.test_lazada_daily import source_frame
from experiments.lazada_daily.report_ablation import check_frame


class OutputActivationTests(unittest.TestCase):
    def test_linear_can_fit_negative_z_target_while_softplus_cannot(self):
        for architecture in ['lstm', 'transformer']:
            with self.subTest(architecture=architecture):
                model = SequenceForecaster(architecture, 7, 2, 6, hidden_dim=4,
                    transformer_dim=8, transformer_heads=2, transformer_layers=1,
                    dropout=0, output_activation='linear')
                with torch.no_grad():
                    for parameter in model.parameters():
                        parameter.zero_()
                    model.head[-1].bias.fill_(-1)
                history = torch.zeros(2, 7, 2)
                auxiliary = torch.zeros(2, 6)
                linear = model(history, auxiliary)
                torch.testing.assert_close(linear, torch.full((2,), -1.))
                model.output_activation = 'softplus'
                self.assertTrue(torch.all(model(history, auxiliary) > 0))

    def test_test_distribution_does_not_change_scalers(self):
        source = source_frame()
        _, _, before, audit = prepare_frames(clean_daily(source))
        mask = source.crawl_date >= audit['test_start']
        source.loc[mask, 'daily_sold'] = 1_000_000
        source.loc[mask, 'price'] = 1_000_000
        _, _, after, _ = prepare_frames(clean_daily(source))
        self.assertEqual(before, after)

    def test_comparison_rejects_changed_test_label(self):
        _, rows, _, _ = prepare_frames(clean_daily(source_frame()))
        frame = rows.loc[rows.split.isin(['validation', 'test']), ['sku', 'date', 'split', 'qty', 'price']].copy()
        frame['predicted_qty'] = 0.
        check_frame(frame, rows)
        frame.loc[frame.index[-1], 'qty'] += 1
        with self.assertRaises(AssertionError):
            check_frame(frame, rows)

    def test_comparison_rejects_different_evaluation_keys(self):
        _, rows, _, _ = prepare_frames(clean_daily(source_frame()))
        frame = rows.loc[rows.split.isin(['validation', 'test']), ['sku', 'date', 'split', 'qty', 'price']].copy()
        frame['predicted_qty'] = 0.
        frame.loc[frame.index[-1], 'date'] += pd.Timedelta(days=1)
        with self.assertRaises(ValueError):
            check_frame(frame, rows)


if __name__ == '__main__':
    unittest.main()
