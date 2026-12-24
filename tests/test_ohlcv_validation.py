"""Regression tests for strict OHLCV normalization."""

import unittest

import numpy as np
import pandas as pd

from quant_engine import _normalize_ohlcv


def valid_frame():
    return pd.DataFrame(
        {
            "Open": [10.0, 11.0],
            "High": [12.0, 13.0],
            "Low": [9.0, 10.0],
            "Close": [11.0, 12.0],
            "Volume": [1000.0, 1200.0],
        },
        index=pd.to_datetime(["2026-01-02", "2026-01-05"]),
    )


class NormalizeOhlcvTests(unittest.TestCase):
    def test_valid_ohlcv_is_returned_as_float(self):
        result = _normalize_ohlcv(valid_frame())
        self.assertIsNotNone(result)
        self.assertEqual(list(result.columns), ["Open", "High", "Low", "Close", "Volume"])
        self.assertTrue(all(dtype == float for dtype in result.dtypes))

    def test_missing_required_column_is_rejected(self):
        self.assertIsNone(_normalize_ohlcv(valid_frame().drop(columns=["Open"])))

    def test_missing_open_high_low_or_volume_is_not_filled(self):
        for column in ("Open", "High", "Low", "Volume"):
            with self.subTest(column=column):
                frame = valid_frame()
                frame.loc[frame.index[0], column] = np.nan
                self.assertIsNone(_normalize_ohlcv(frame))

    def test_non_numeric_values_are_rejected(self):
        frame = valid_frame()
        frame.loc[frame.index[0], "Volume"] = "unknown"
        self.assertIsNone(_normalize_ohlcv(frame))

    def test_non_positive_prices_are_rejected(self):
        frame = valid_frame()
        frame.loc[frame.index[0], "Close"] = 0
        self.assertIsNone(_normalize_ohlcv(frame))

    def test_negative_volume_is_rejected(self):
        frame = valid_frame()
        frame.loc[frame.index[0], "Volume"] = -1
        self.assertIsNone(_normalize_ohlcv(frame))

    def test_inconsistent_high_low_bounds_are_rejected(self):
        frame = valid_frame()
        frame.loc[frame.index[0], "High"] = 10.5
        self.assertIsNone(_normalize_ohlcv(frame))
        frame = valid_frame()
        frame.loc[frame.index[0], "Low"] = 10.5
        self.assertIsNone(_normalize_ohlcv(frame))

    def test_duplicate_dates_are_rejected(self):
        frame = valid_frame()
        frame.index = pd.to_datetime(["2026-01-02", "2026-01-02"])
        self.assertIsNone(_normalize_ohlcv(frame))

    def test_unsorted_dates_are_rejected(self):
        frame = valid_frame().iloc[::-1]
        self.assertIsNone(_normalize_ohlcv(frame))

    def test_invalid_date_is_rejected(self):
        frame = valid_frame()
        frame.index = ["not-a-date", "2026-01-05"]
        self.assertIsNone(_normalize_ohlcv(frame))

    def test_empty_input_is_rejected(self):
        self.assertIsNone(_normalize_ohlcv(pd.DataFrame()))


if __name__ == "__main__":
    unittest.main()
