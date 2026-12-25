"""Tests for fail-closed option-chain inputs and GEX availability."""

import unittest

import numpy as np
import pandas as pd

from quant_engine import QuantEngine


class OptionInputIntegrityTests(unittest.TestCase):
    def setUp(self):
        self.engine = object.__new__(QuantEngine)

    def test_missing_iv_does_not_fall_back_to_default_volatility(self):
        raw = pd.DataFrame(
            {"strike": [100.0], "openInterest": [25], "volume": [4], "impliedVolatility": [np.nan]}
        )

        result = self.engine._option_frame(raw, 100.0, "2027-01-15", "call")

        self.assertEqual(len(result), 1)
        self.assertFalse(bool(result.iloc[0]["iv_valid"]))
        self.assertFalse(bool(result.iloc[0]["gex_input_valid"]))
        self.assertTrue(np.isnan(result.iloc[0]["gamma"]))
        self.assertTrue(np.isnan(result.iloc[0]["gex"]))

    def test_valid_iv_and_open_interest_produce_gex(self):
        raw = pd.DataFrame(
            {"strike": [100.0], "openInterest": [25], "volume": [4], "impliedVolatility": [0.35]}
        )

        result = self.engine._option_frame(raw, 100.0, "2027-01-15", "call")

        self.assertTrue(bool(result.iloc[0]["iv_valid"]))
        self.assertTrue(bool(result.iloc[0]["gex_input_valid"]))
        self.assertTrue(np.isfinite(result.iloc[0]["gamma"]))
        self.assertTrue(np.isfinite(result.iloc[0]["gex"]))

    def test_missing_or_negative_open_interest_is_not_zero_filled_or_clipped(self):
        raw = pd.DataFrame(
            {
                "strike": [95.0, 105.0],
                "openInterest": [np.nan, -3],
                "volume": [np.nan, -2],
                "impliedVolatility": [0.3, 0.3],
            }
        )

        result = self.engine._option_frame(raw, 100.0, "2027-01-15", "call")

        self.assertTrue(result["open_interest"].isna().all())
        self.assertTrue(result["volume"].isna().all())
        self.assertFalse(result["gex_input_valid"].any())

    def test_zero_open_interest_has_known_zero_gex_without_inventing_iv(self):
        raw = pd.DataFrame(
            {"strike": [100.0], "openInterest": [0], "volume": [0], "impliedVolatility": [np.nan]}
        )

        result = self.engine._option_frame(raw, 100.0, "2027-01-15", "call")

        self.assertFalse(bool(result.iloc[0]["iv_valid"]))
        self.assertTrue(bool(result.iloc[0]["gex_input_valid"]))
        self.assertEqual(float(result.iloc[0]["gex"]), 0.0)


if __name__ == "__main__":
    unittest.main()
