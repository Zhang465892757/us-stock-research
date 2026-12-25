import unittest

import pandas as pd

from quant_engine import QuantEngine


class FcfPeriodIntegrityTests(unittest.TestCase):
    @staticmethod
    def _engine(info, ttm_cashflow):
        engine = QuantEngine.__new__(QuantEngine)
        engine._statement_cache = {}
        engine._info_source = {}
        engine._get_info = lambda ticker, spot=None: info
        engine._get_ttm_cashflow_statement = lambda ticker: ttm_cashflow
        engine._estimate_roic = lambda ticker, data: (None, "unavailable")
        return engine

    @staticmethod
    def _cashflow(rows, values, period="2025-12-31"):
        return pd.DataFrame(values, index=rows, columns=[period])

    def test_verified_ttm_statement_fcf_is_used_for_yield(self):
        statement = self._cashflow(["Free Cash Flow"], [[250.0]])
        engine = self._engine(
            {"marketCap": 10000.0, "freeCashflow": 999.0},
            statement,
        )

        result = engine._fundamentals("TEST")

        self.assertEqual(result["fcf"], 250.0)
        self.assertEqual(result["fcf_source"], "ttm_cashflow_statement")
        self.assertEqual(result["fcf_period_basis"], "provider_reported_trailing_twelve_months")
        self.assertEqual(result["fcf_yield_pct"], 2.5)
        self.assertTrue(result["fcf_yield_available"])

    def test_ttm_fcf_can_be_derived_from_same_ttm_statement(self):
        statement = self._cashflow(
            ["Operating Cash Flow", "Capital Expenditure"],
            [[400.0], [-100.0]],
        )
        engine = self._engine({"marketCap": 10000.0}, statement)

        result = engine._fundamentals("TEST")

        self.assertEqual(result["fcf"], 300.0)
        self.assertEqual(result["fcf_source"], "ttm_cashflow_statement_derived")
        self.assertEqual(result["fcf_yield_pct"], 3.0)

    def test_info_fcf_is_visible_but_not_scored_without_verified_period(self):
        engine = self._engine(
            {"marketCap": 10000.0, "freeCashflow": 500.0},
            None,
        )

        result = engine._fundamentals("TEST")

        self.assertEqual(result["fcf"], 500.0)
        self.assertEqual(result["fcf_source"], "info_period_unverified")
        self.assertEqual(result["fcf_period_basis"], "provider_defined_period_unverified")
        self.assertIsNone(result["fcf_yield_pct"])
        self.assertFalse(result["fcf_yield_available"])
        self.assertEqual(result["fcf_yield_unavailable_reason"], "fcf_period_unverified")

    def test_missing_ttm_statement_does_not_fall_back_to_annual_cashflow(self):
        class FakeTicker:
            cashflow = pd.DataFrame(
                [[900.0]],
                index=["Free Cash Flow"],
                columns=["2025-12-31"],
            )
            ttm_cashflow = None

        engine = QuantEngine.__new__(QuantEngine)
        engine._statement_cache = {}
        engine._yf_ticker = lambda ticker: FakeTicker()

        self.assertIsNone(engine._get_ttm_cashflow_statement("TEST"))

    def test_missing_fcf_and_ttm_statement_remains_unavailable(self):
        engine = self._engine({"marketCap": 10000.0}, None)

        result = engine._fundamentals("TEST")

        self.assertIsNone(result["fcf"])
        self.assertIsNone(result["fcf_yield_pct"])
        self.assertEqual(result["fcf_yield_unavailable_reason"], "ttm_cashflow_unavailable")


if __name__ == "__main__":
    unittest.main()
