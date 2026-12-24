"""Regression tests for the fail-closed historical price-source policy."""

import unittest
from unittest.mock import Mock, patch

import pandas as pd

from quant_engine import DataUnavailableError, QuantEngine


class PriceAdjustmentPolicyTests(unittest.TestCase):
    @patch("quant_engine._fetch_sina_history")
    @patch("quant_engine._download_batch", return_value=None)
    def test_prefetch_does_not_fall_back_to_unverified_sina(self, _download, sina):
        engine = QuantEngine()

        result = engine.prefetch_histories(["AAPL"], period="6mo")

        self.assertEqual(result, {"requested": 1, "fetched": 0, "failed": 1})
        sina.assert_not_called()
        self.assertNotIn("AAPL", engine._history_cache)

    @patch("quant_engine._fetch_sina_history")
    @patch("quant_engine._download_batch", return_value=None)
    def test_single_ticker_fetch_fails_closed_without_sina(self, _download, sina):
        engine = QuantEngine()
        ticker = Mock()
        ticker.history.return_value = pd.DataFrame()
        engine._yf_ticker = Mock(return_value=ticker)

        with self.assertRaisesRegex(DataUnavailableError, "复权口径未核实"):
            engine.fetch_history("AAPL", period="1y")

        sina.assert_not_called()
        self.assertNotIn("AAPL", engine._history_cache)


if __name__ == "__main__":
    unittest.main()
