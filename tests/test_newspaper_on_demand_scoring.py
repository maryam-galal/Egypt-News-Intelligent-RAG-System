"""Regression coverage for newspaper candidate reputation ordering."""
import unittest

from src.newspaper_on_demand_discovery import (
    _publisher_quality_score,
    rank_newspaper_candidates,
)


class NewspaperCandidateScoringTests(unittest.TestCase):
    def test_reuses_existing_known_publisher_bonus_without_excluding_others(self):
        trusted_url = "https://www.masrawy.com/news/example"
        international_url = "https://www.reuters.com/world/example"
        self.assertEqual(_publisher_quality_score(trusted_url), 0.10)
        self.assertEqual(_publisher_quality_score(international_url), 0.0)

        candidates = [
            {"url": international_url, "title": "Egypt impact update"},
            {"url": trusted_url, "title": "Egypt impact update"},
        ]
        ranked = rank_newspaper_candidates(candidates)
        self.assertEqual(ranked[0]["url"], trusted_url)
        self.assertEqual(len(ranked), 2)
        self.assertEqual(ranked[1]["url"], international_url)

    def test_tied_publisher_scores_keep_discovery_order(self):
        candidates = [
            {"url": "https://www.reuters.com/world/first"},
            {"url": "https://www.bbc.com/news/second"},
        ]
        self.assertEqual(rank_newspaper_candidates(candidates), candidates)


if __name__ == "__main__":
    unittest.main()
