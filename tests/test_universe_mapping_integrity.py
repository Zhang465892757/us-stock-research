import re
import unittest

import config


class UniverseMappingIntegrityTests(unittest.TestCase):
    def test_top100_universe_has_100_unique_normalized_symbols(self):
        self.assertEqual(len(config.TOP100_TICKERS), 100)
        self.assertEqual(len(set(config.TOP100_TICKERS)), len(config.TOP100_TICKERS))
        for ticker in config.TOP100_TICKERS:
            self.assertEqual(ticker, ticker.strip().upper())
            self.assertRegex(ticker, re.compile(r"^[A-Z][A-Z0-9]*(?:-[A-Z])?$"))

    def test_sector_etf_references_resolve_to_declared_etfs(self):
        valid_etfs = set(config.INDUSTRY_ETF_MAP.values()) | {config.BENCHMARK_ETF}
        self.assertTrue(set(config.TICKER_SECTOR_ETF.values()).issubset(valid_etfs))

    def test_sector_mapping_keys_are_universe_or_explicit_auxiliary_symbols(self):
        # MDLZ is intentionally retained as an auxiliary mapping outside TOP100_TICKERS.
        allowed = set(config.TOP100_TICKERS) | {"MDLZ"}
        self.assertTrue(set(config.TICKER_SECTOR_ETF).issubset(allowed))
        self.assertTrue(set(config.TOP100_TICKERS).issubset(config.TICKER_SECTOR_ETF))

    def test_supply_chain_symbols_resolve_within_universe(self):
        universe = set(config.TOP100_TICKERS)
        for ticker, relationships in config.SUPPLY_CHAIN_MAP.items():
            self.assertIn(ticker, universe)
            self.assertTrue(set(relationships.get("upstream", [])).issubset(universe))
            self.assertTrue(set(relationships.get("downstream", [])).issubset(universe))

    def test_sector_etf_mapping_is_disclosed_as_heuristic_proxy(self):
        self.assertEqual(
            config.TICKER_SECTOR_ETF_BASIS,
            "heuristic_sector_proxy_not_official_classification",
        )
        self.assertIn("not an official industry classification", config.TICKER_SECTOR_ETF_NOTE)

    def test_medical_device_companies_use_medical_device_proxy(self):
        for ticker in ("MDT", "BSX", "SYK", "ISRG"):
            self.assertEqual(config.TICKER_SECTOR_ETF[ticker], "IHI")

    def test_insurers_use_insurance_industry_proxy(self):
        self.assertEqual(config.TICKER_SECTOR_ETF["CB"], "KIE")
        self.assertEqual(config.TICKER_SECTOR_ETF["PGR"], "KIE")

    def test_spacex_uses_aerospace_defense_proxy_not_communications(self):
        self.assertEqual(config.TICKER_SECTOR_ETF["SPCX"], "ITA")


if __name__ == "__main__":
    unittest.main()
