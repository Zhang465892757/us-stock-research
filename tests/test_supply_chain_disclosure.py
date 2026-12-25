import unittest

import config
from quant_engine import _supply_chain_edge_metadata


class SupplyChainDisclosureTests(unittest.TestCase):
    def test_supply_chain_relationships_are_explicitly_unverified(self):
        self.assertEqual(
            config.SUPPLY_CHAIN_RELATIONSHIP_STATUS,
            "unverified_industry_inference",
        )

    def test_verified_edges_have_company_disclosure_provenance(self):
        for peer, expected_type in (("TSM", "wafer_foundry_partner"), ("MU", "memory_supplier")):
            edge = config.SUPPLY_CHAIN_EDGE_EVIDENCE[("NVDA", peer)]
            self.assertEqual(edge["evidence_status"], "verified_company_disclosure")
            self.assertEqual(edge["relationship_type"], expected_type)
            self.assertIn("sec.gov/Archives/edgar", edge["source_url"])
            self.assertEqual(edge["source_date"], "2026-02-25")

    def test_edge_metadata_supports_reverse_view_and_unverified_fallback(self):
        forward = _supply_chain_edge_metadata("NVDA", "TSM")
        reverse = _supply_chain_edge_metadata("TSM", "NVDA")
        unknown = _supply_chain_edge_metadata("NVDA", "ASML")
        self.assertEqual(forward["evidence_status"], "verified_company_disclosure")
        self.assertEqual(reverse["evidence_status"], "verified_company_disclosure")
        self.assertEqual(reverse["evidence_direction"], "reverse_edge_view")
        self.assertEqual(unknown["evidence_status"], "unverified_industry_inference")
        self.assertIsNone(unknown["source_url"])

    def test_supply_chain_nodes_are_known_universe_symbols(self):
        universe = set(config.TOP100_TICKERS)
        for ticker, relationships in config.SUPPLY_CHAIN_MAP.items():
            self.assertIn(ticker, universe)
            self.assertTrue(set(relationships.get("upstream", [])).issubset(universe))
            self.assertTrue(set(relationships.get("downstream", [])).issubset(universe))


if __name__ == "__main__":
    unittest.main()
