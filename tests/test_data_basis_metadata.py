"""Tests for explicit historical price and volume basis metadata."""

import unittest

from quant_engine import _history_data_policy


class HistoryDataPolicyTests(unittest.TestCase):
    def test_yahoo_policy_discloses_adjusted_ohlc_and_unmodified_volume(self):
        policy = _history_data_policy("yahoo")

        self.assertIn("auto_adjust=True", policy["price_basis"])
        self.assertIn("does not transform", policy["volume_basis"])
        self.assertIn("not independently verified", policy["volume_corporate_action_status"])
        self.assertIn("no additional local volume adjustment", policy["volume_corporate_action_status"])

    def test_sina_policy_does_not_claim_verified_adjustments(self):
        policy = _history_data_policy("sina")

        self.assertIn("unverified", policy["price_basis"])
        self.assertIn("unverified", policy["volume_basis"])

    def test_unknown_source_is_not_mislabeled(self):
        policy = _history_data_policy("")

        self.assertIn("Unknown", policy["price_basis"])
        self.assertIn("Unknown", policy["volume_basis"])


if __name__ == "__main__":
    unittest.main()
