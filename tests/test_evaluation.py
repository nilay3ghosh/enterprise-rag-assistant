
import unittest

from src.evaluation import (
    recall_at_k,
    precision_at_k,
    reciprocal_rank
)


class TestEvaluation(unittest.TestCase):

    def test_recall_at_k(self):
        retrieved = ["a.pdf", "b.pdf", "c.pdf"]
        relevant = ["a.pdf", "c.pdf"]

        self.assertEqual(
            recall_at_k(retrieved, relevant, 3),
            1.0
        )

    def test_partial_recall(self):
        retrieved = ["a.pdf", "b.pdf"]
        relevant = ["a.pdf", "c.pdf"]

        self.assertEqual(
            recall_at_k(retrieved, relevant, 2),
            0.5
        )

    def test_precision_at_k(self):
        retrieved = ["a.pdf", "b.pdf", "c.pdf"]
        relevant = ["a.pdf", "c.pdf"]

        self.assertAlmostEqual(
            precision_at_k(retrieved, relevant, 3),
            2 / 3
        )

    def test_reciprocal_rank(self):
        retrieved = ["a.pdf", "b.pdf", "c.pdf"]
        relevant = ["c.pdf"]

        self.assertAlmostEqual(
            reciprocal_rank(retrieved, relevant),
            1 / 3
        )

    def test_no_relevant_result(self):
        retrieved = ["a.pdf", "b.pdf"]
        relevant = ["c.pdf"]

        self.assertEqual(
            reciprocal_rank(retrieved, relevant),
            0.0
        )

    def test_empty_results(self):
        self.assertEqual(
            precision_at_k([], ["a.pdf"], 5),
            0.0
        )


if __name__ == "__main__":
    unittest.main()
