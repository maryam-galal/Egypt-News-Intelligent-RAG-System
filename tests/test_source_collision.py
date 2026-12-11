import unittest
from unittest.mock import Mock

from src.db_loader import _upsert_article


class CanonicalUrlOwnershipTests(unittest.TestCase):
    def test_youtube_cannot_take_over_existing_newspaper_canonical_url(self):
        cur = Mock()
        cur.fetchone.return_value = (None,)
        with self.assertRaisesRegex(ValueError, "different Gold source document"):
            _upsert_article(cur, {"canonical_url": "https://example.invalid/story"}, source_document_id=42)
        cur.execute.assert_called_once()


if __name__ == "__main__":
    unittest.main()
