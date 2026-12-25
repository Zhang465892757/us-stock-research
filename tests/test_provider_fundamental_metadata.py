import unittest

from quant_engine import QuantEngine


class ProviderFundamentalMetadataTests(unittest.TestCase):
    @staticmethod
    def _engine(info):
        engine = QuantEngine.__new__(QuantEngine)
        engine._statement_cache = {}
        engine._info_source = {"TEST": "yfinance"}
        engine._get_info = lambda ticker, spot=None: info
        engine._get_ttm_cashflow_statement = lambda ticker: None
        engine._estimate_roic = lambda ticker, data: (None, "unavailable")
        return engine

    def test_roe_and_other_info_metrics_disclose_unverified_provider_periods(self):
        info = {
            "returnOnEquity": 0.18,
            "forwardPE": 22.0,
            "trailingPE": 28.0,
            "trailingPegRatio": 1.7,
            "profitMargins": 0.24,
            "dividendYield": 0.01,
            "priceToBook": 5.0,
            "trailingEps": 8.0,
            "forwardEps": 10.0,
        }
        result = self._engine(info)._fundamentals("TEST")

        self.assertEqual(result["roe_pct"], 18.0)
        self.assertEqual(result["roe_source"], "yfinance.info.returnOnEquity")
        self.assertEqual(result["roe_period_basis"], "provider_defined_not_independently_verified")
        metadata = result["fundamental_metric_metadata"]
        self.assertEqual(metadata["forward_pe"]["period_basis"], "provider_defined_not_independently_verified")
        self.assertEqual(metadata["trailing_pe"]["period_basis"], "provider_defined_not_independently_verified")
        self.assertEqual(metadata["peg"]["provider_field"], "trailingPegRatio")
        self.assertEqual(metadata["profit_margin_pct"]["provider_field"], "profitMargins")
        self.assertEqual(metadata["trailing_eps"]["provider_field"], "trailingEps")
        self.assertEqual(metadata["forward_eps"]["provider_field"], "forwardEps")

    def test_roe_source_metadata_uses_actual_provider_source(self):
        engine = self._engine({"returnOnEquity": 0.22})
        engine._info_source["TEST"] = "nasdaq"
        result = engine._fundamentals("TEST")

        self.assertEqual(result["roe_pct"], 22.0)
        self.assertEqual(result["roe_source"], "nasdaq.info.returnOnEquity")
        self.assertEqual(result["roe_period_basis"], "provider_defined_not_independently_verified")

        engine._info_source["TEST"] = "yfinance+nasdaq"
        mixed = engine._fundamentals("TEST")
        self.assertEqual(mixed["roe_source"], "yfinance.info.returnOnEquity")

    def test_missing_info_metrics_are_marked_unavailable_not_period_verified(self):
        result = self._engine({"marketCap": 1000.0})._fundamentals("TEST")

        self.assertIsNone(result["roe_pct"])
        self.assertEqual(result["roe_source"], "missing")
        self.assertEqual(result["roe_period_basis"], "unavailable")
        for metric in result["fundamental_metric_metadata"].values():
            self.assertEqual(metric["period_basis"], "unavailable")

    def test_ttm_cashflow_metadata_is_reported_separately_from_annual_cashflow(self):
        result = self._engine({"marketCap": 1000.0})._fundamentals("TEST")

        self.assertIn("cashflow_ttm", result["statement_periods"])
        self.assertEqual(result["statement_periods"]["cashflow_ttm"]["period_basis"], "unavailable")


if __name__ == "__main__":
    unittest.main()
