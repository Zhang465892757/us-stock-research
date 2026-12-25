import unittest

import numpy as np
import pandas as pd

from quant_engine import QuantEngine


class FundamentalPeriodIntegrityTests(unittest.TestCase):
    def test_statement_value_uses_latest_report_period_not_column_position(self):
        statement = pd.DataFrame(
            [[100.0, 125.0, 90.0]],
            index=["Operating Income"],
            columns=["2024-12-31", "2025-12-31", "2023-12-31"],
        )

        value = QuantEngine._find_statement_value(statement, ["Operating Income"])

        self.assertEqual(value, 125.0)

    def test_statement_period_metadata_reports_latest_period(self):
        statement = pd.DataFrame(
            [[1.0, 2.0]],
            index=["Revenue"],
            columns=["2024-12-31", "2025-03-31"],
        )

        metadata = QuantEngine._statement_period_metadata(statement)

        self.assertEqual(metadata["period_end"], "2025-03-31")
        self.assertEqual(metadata["period_count"], 2)
        self.assertEqual(metadata["period_basis"], "statement_column_dates")

    def test_statement_period_metadata_does_not_invent_unknown_date(self):
        statement = pd.DataFrame([[1.0, 2.0]], columns=["Current", "Prior"])

        metadata = QuantEngine._statement_period_metadata(statement)

        self.assertIsNone(metadata["period_end"])
        self.assertEqual(metadata["period_basis"], "column_labels_unverified")

    def test_non_finite_statement_values_are_ignored(self):
        statement = pd.DataFrame(
            [[np.inf, 42.0]],
            index=["EBIT"],
            columns=["2025-12-31", "2024-12-31"],
        )

        value = QuantEngine._find_statement_value(statement, ["EBIT"])

        self.assertEqual(value, 42.0)


if __name__ == "__main__":
    unittest.main()
