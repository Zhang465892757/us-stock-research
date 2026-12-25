import unittest

import pandas as pd

from quant_engine import QuantEngine


class RoicPeriodSourceIntegrityTests(unittest.TestCase):
    @staticmethod
    def _engine(income, balance):
        engine = QuantEngine.__new__(QuantEngine)
        statements = {"income": income, "balance": balance}
        engine._get_statement = lambda ticker, kind: statements[kind]
        return engine

    @staticmethod
    def _income(period="2025-12-31"):
        return pd.DataFrame(
            [[100.0], [100.0], [20.0]],
            index=["EBIT", "Pretax Income", "Tax Provision"],
            columns=[period],
        )

    @staticmethod
    def _balance(period="2025-12-31"):
        return pd.DataFrame(
            [[50.0], [200.0], [30.0]],
            index=["Total Debt", "Stockholders Equity", "Cash And Cash Equivalents"],
            columns=[period],
        )

    def test_statement_roic_requires_matching_report_periods(self):
        engine = self._engine(self._income("2025-12-31"), self._balance("2025-09-30"))

        value, source = engine._estimate_roic("TEST", {})

        self.assertIsNone(value)
        self.assertEqual(source, "statement_period_mismatch_or_unverified")

    def test_statement_roic_uses_same_period_statement_inputs(self):
        engine = self._engine(self._income(), self._balance())

        value, source = engine._estimate_roic("TEST", {})

        self.assertAlmostEqual(value, 80.0 / 220.0 * 100.0)
        self.assertEqual(source, "estimated_same_period_statement_ending_capital")

    def test_missing_latest_period_tax_is_not_filled_from_older_period(self):
        income = pd.DataFrame(
            [[100.0, 90.0], [100.0, 90.0], [None, 18.0]],
            index=["EBIT", "Pretax Income", "Tax Provision"],
            columns=["2025-12-31", "2024-12-31"],
        )
        engine = self._engine(income, self._balance())

        value, source = engine._estimate_roic("TEST", {})

        self.assertIsNone(value)
        self.assertEqual(source, "missing_income_tax_inputs")

    def test_missing_latest_balance_value_is_not_filled_from_older_period(self):
        balance = pd.DataFrame(
            [[None, 50.0], [200.0, 180.0], [30.0, 25.0]],
            index=["Total Debt", "Stockholders Equity", "Cash And Cash Equivalents"],
            columns=["2025-12-31", "2024-12-31"],
        )
        engine = self._engine(self._income(), balance)

        value, source = engine._estimate_roic("TEST", {})

        self.assertIsNone(value)
        self.assertEqual(source, "missing_same_period_balance_inputs")

    def test_provider_roic_is_explicitly_marked_period_unverified(self):
        engine = self._engine(None, None)

        value, source = engine._estimate_roic("TEST", {"returnOnInvestedCapital": 0.15})

        self.assertEqual(value, 15.0)
        self.assertEqual(source, "provider_reported_period_unverified")

    def test_statement_roic_never_fills_missing_balance_inputs_from_info(self):
        balance = pd.DataFrame(
            [[200.0], [30.0]],
            index=["Stockholders Equity", "Cash And Cash Equivalents"],
            columns=["2025-12-31"],
        )
        engine = self._engine(self._income(), balance)
        info = {"totalDebt": 50.0, "totalCash": 30.0}

        value, source = engine._estimate_roic("TEST", info)

        self.assertIsNone(value)
        self.assertEqual(source, "missing_same_period_balance_inputs")


if __name__ == "__main__":
    unittest.main()
