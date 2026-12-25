import unittest

import config


class SupplyChainDisclosureTests(unittest.TestCase):
    def test_supply_chain_relationships_are_explicitly_unverified(self):
        self.assertEqual(
            config.SUPPLY_CHAIN_RELATIONSHIP_STATUS,
            "unverified_industry_inference",
        )

    def test_supply_chain_nodes_are_known_universe_symbols(self):
        universe = set(config.TOP100_TICKERS)
        for ticker, relationships in config.SUPPLY_CHAIN_MAP.items():
            self.assertIn(ticker, universe)
            self.assertTrue(set(relationships.get("upstream", [])).issubset(universe))
            self.assertTrue(set(relationships.get("downstream", [])).issubset(universe))


if __name__ == "__main__":
    unittest.main()
