
import unittest

from unittest.mock import Mock

from src.rag_pipeline import RAGPipeline
from src.citation_validator import validate_citations
from src.generator import Generator


class TestCitationValidator(unittest.TestCase):

    def test_valid_citation(self):

        documents = [
            {"source": "report.pdf", "page": 1}
        ]

        answer = "The report explains the topic [S1]."

        result = validate_citations(
            answer,
            documents
        )

        self.assertEqual(
            result["valid_citations"],
            ["S1"]
        )

        self.assertEqual(
            result["invalid_citations"],
            []
        )

    def test_invalid_citation(self):

        documents = [
            {"source": "report.pdf", "page": 1}
        ]

        answer = "The report explains the topic [S8]."

        result = validate_citations(
            answer,
            documents
        )

        self.assertEqual(
            result["invalid_citations"],
            ["S8"]
        )

        self.assertNotIn(
            "[S8]",
            result["answer"]
        )

    def test_context_generation(self):

        documents = [
            {
                "source": "report.pdf",
                "page": 4,
                "language": "english",
                "text": "Artificial intelligence is a field of CS."
            }
        ]

        generator = Generator.__new__(Generator)
        context = generator.build_context(documents)

        self.assertIn("[S1]", context)

        self.assertIn("report.pdf", context)

        self.assertIn("Artificial intelligence", context)


class TestRAGPipeline(unittest.TestCase):

    def setUp(self):

        self.documents = [
            {
                "chunk_id": "chunk_1",
                "text": "Artificial intelligence is a field of CS.",
                "source": "report.pdf",
                "page": 4,
                "language": "english",
                "rrf_score": 0.03
            }
        ]

        self.hybrid_search = Mock()

        self.hybrid_search.search.return_value = (
            self.documents
        )

        self.generator = Mock()

        self.generator.generate_answer.return_value = {
            "answer": "AI is a field of computer science [S1].",
            "usage": {
                "prompt_tokens": 100,
                "completion_tokens": 20,
                "total_tokens": 120
            },
            "model": "test-model"
        }

        self.pipeline = RAGPipeline(
            hybrid_search=self.hybrid_search,
            generator=self.generator,
            reranker=None,
            top_k=5,
            candidate_k=20
        )

    def test_pipeline_answer(self):

        result = self.pipeline.answer(
            "What is AI?"
        )

        self.assertIn(
            "AI is a field",
            result["answer"]
        )

        self.assertEqual(
            result["retrieved_count"],
            1
        )

    def test_pipeline_sources(self):

        result = self.pipeline.answer(
            "What is AI?"
        )

        self.assertEqual(
            result["sources"][0]["source"],
            "report.pdf"
        )

        self.assertEqual(
            result["sources"][0]["page"],
            4
        )

    def test_empty_query(self):

        with self.assertRaises(ValueError):

            self.pipeline.answer("")

    def test_no_retrieved_documents(self):

        self.hybrid_search.search.return_value = []

        result = self.pipeline.answer(
            "Question without evidence"
        )

        self.assertEqual(
            result["retrieved_count"],
            0
        )

        self.generator.generate_answer.assert_not_called()


if __name__ == "__main__":
    unittest.main()
