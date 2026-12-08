
import json

from src.config import CHUNKS_JSONL
from src.vector_store import VectorStore


def load_chunks():

    if not CHUNKS_JSONL.exists():
        raise FileNotFoundError(
            f"Chunks file not found: {CHUNKS_JSONL}"
        )

    chunks = []

    with open(
        CHUNKS_JSONL,
        "r",
        encoding="utf-8"
    ) as file:

        for line_number, line in enumerate(file, 1):

            if not line.strip():
                continue

            try:
                item = json.loads(line)

                required_fields = [
                    "chunk_id",
                    "text",
                    "source",
                    "page",
                    "language",
                    "chunk_index"
                ]

                for field in required_fields:

                    if field not in item:
                        raise ValueError(
                            f"Missing field: {field}"
                        )

                chunks.append(item)

            except (json.JSONDecodeError, ValueError) as error:

                raise ValueError(
                    f"Invalid record at line {line_number}: {error}"
                ) from error

    return chunks


def main():

    chunks = load_chunks()

    if not chunks:
        raise ValueError("No chunks available for indexing.")

    store = VectorStore()

    print("Total chunks:", len(chunks))

    inserted = store.add_documents(chunks)

    print("\nVector indexing completed.")

    print("Chunks processed:", inserted)

    print("Total vectors in database:", store.count())


if __name__ == "__main__":
    main()
