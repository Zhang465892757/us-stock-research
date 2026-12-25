"""Regression tests for point-in-time volatility normalization."""

import unittest

import numpy as np
import pandas as pd

from quant_engine import _expanding_zscore


class ExpandingZScoreTests(unittest.TestCase):
    def test_future_observations_do_not_change_prior_z_scores(self):
        history = pd.Series(np.linspace(0.5, 2.0, 120), name="volatility")
        extended = pd.concat(
            [history, pd.Series([25.0, 40.0, 80.0], name="volatility")],
            ignore_index=True,
        )

        historical_scores = _expanding_zscore(history, min_periods=20)
        extended_scores = _expanding_zscore(extended, min_periods=20).iloc[: len(history)]

        pd.testing.assert_series_equal(
            historical_scores.reset_index(drop=True),
            extended_scores.reset_index(drop=True),
            check_names=False,
        )

    def test_scores_are_unavailable_before_minimum_observations(self):
        values = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0])
        result = _expanding_zscore(values, min_periods=4)

        self.assertTrue(result.iloc[:3].isna().all())
        self.assertTrue(np.isfinite(result.iloc[3:]).all())

    def test_constant_values_do_not_produce_infinite_scores(self):
        result = _expanding_zscore(pd.Series([2.0] * 10), min_periods=4)

        self.assertFalse(np.isinf(result.dropna()).any())


if __name__ == "__main__":
    unittest.main()
