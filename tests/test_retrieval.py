
import unittest

from src.hybrid_search import HybridSearch
from src.keyword_search import KeywordSearch


class FakeVectorStore:

    def search(self, query, top_k=5):

        return [
            {
                "chunk_id": "A",
                "text": "Artificial intelligence introduction.",
                "metadata": {
                    "source": "ai.pdf",
                    "page": 1,
                    "language": "english",
                    "chunk_index": 0
                },
                "distance": 0.1
            },
            {
                "chunk_id": "B",
                "text": "Machine learning explanation.",
                "metadata": {
                    "source": "ml.pdf",
                    "page": 2,
                    "language": "english",
                    "chunk_index": 0
                },
                "distance": 0.2
            }
        ][:top_k]


class FakeKeywordSearch:

    def search(self, query, top_k=5):

        return [
            {
                "chunk_id": "B",
                "text": "Machine learning explanation.",
                "source": "ml.pdf",
                "page": 2,
                "language": "english",
                "chunk_index": 0
            },
            {
                "chunk_id": "C",
                "text": "Deep learning introduction.",
                "source": "dl.pdf",
                "page": 3,
                "language": "english",
                "chunk_index": 0
            }
        ][:top_k]


class TestKeywordSearch(unittest.TestCase):

    def test_tokenization(self):

        tokens = KeywordSearch.tokenize(
            "Artificial Intelligence 2026"
        )

        self.assertIn("artificial", tokens)

        self.assertIn("intelligence", tokens)

        self.assertIn("2026", tokens)

    def test_hindi_tokenization(self):

        tokens = KeywordSearch.tokenize(
            "भारत एक देश है"
        )

        self.assertIn("भारत", tokens)


class TestHybridSearch(unittest.TestCase):

    def setUp(self):

        self.hybrid = HybridSearch(
            vector_store=FakeVectorStore(),
            keyword_search=FakeKeywordSearch()
        )

    def test_result_count(self):

        results = self.hybrid.search(
            "machine learning",
            top_k=3
        )

        self.assertEqual(len(results), 3)

    def test_duplicate_removal(self):

        results = self.hybrid.search(
            "machine learning",
            top_k=3
        )

        ids = [
            result["chunk_id"]
            for result in results
        ]

        self.assertEqual(len(ids), len(set(ids)))

    def test_rrf_combination(self):

        results = self.hybrid.search(
            "machine learning",
            top_k=3
        )

        result_b = next(
            result for result in results
            if result["chunk_id"] == "B"
        )

        self.assertIn(
            "semantic",
            result_b["retrieved_by"]
        )

        self.assertIn(
            "keyword",
            result_b["retrieved_by"]
        )

    def test_invalid_query(self):

        with self.assertRaises(ValueError):

            self.hybrid.search("")


if __name__ == "__main__":
    unittest.main()
