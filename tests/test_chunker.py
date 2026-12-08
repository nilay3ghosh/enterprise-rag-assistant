
import unittest

from src.chunker import chunk_text
from src.config import CHUNK_SIZE


class TestChunker(unittest.TestCase):

    def test_multiple_chunks(self):

        text = "Artificial intelligence. " * 150

        chunks = chunk_text(
            text,
            "test.pdf",
            1,
            "english"
        )

        self.assertGreater(len(chunks), 1)

    def test_chunk_size(self):

        text = "Machine learning " * 200

        chunks = chunk_text(
            text,
            "test.pdf",
            1,
            "english"
        )

        for chunk in chunks:
            self.assertLessEqual(
                len(chunk["text"]),
                CHUNK_SIZE
            )

    def test_metadata(self):

        chunks = chunk_text(
            "This is a test document.",
            "sample.pdf",
            5,
            "english"
        )

        self.assertEqual(chunks[0]["source"], "sample.pdf")
        self.assertEqual(chunks[0]["page"], 5)
        self.assertEqual(chunks[0]["language"], "english")

    def test_deterministic_ids(self):

        text = "This is a sample document."

        first = chunk_text(text, "test.pdf", 1, "english")
        second = chunk_text(text, "test.pdf", 1, "english")

        self.assertEqual(
            first[0]["chunk_id"],
            second[0]["chunk_id"]
        )

    def test_empty_text(self):

        result = chunk_text(
            "",
            "test.pdf",
            1,
            "english"
        )

        self.assertEqual(result, [])


if __name__ == "__main__":
    unittest.main()
