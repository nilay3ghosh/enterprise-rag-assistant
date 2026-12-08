
import json

from src.config import (
    CHUNKS_JSONL,
    RETRIEVAL_TOP_K,
    RETRIEVAL_CANDIDATE_K
)

from src.vector_store import VectorStore
from src.keyword_search import KeywordSearch
from src.hybrid_search import HybridSearch
from src.reranker import Reranker
from src.generator import Generator
from src.rag_pipeline import RAGPipeline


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

            if line.strip():

                try:
                    chunks.append(json.loads(line))

                except json.JSONDecodeError as error:
                    raise ValueError(
                        f"Invalid JSON at line {line_number}"
                    ) from error

    if not chunks:
        raise ValueError("No document chunks available.")

    return chunks


def build_pipeline():

    print("\nLoading processed document chunks...")

    chunks = load_chunks()

    print("Total chunks:", len(chunks))

    print("\nInitializing ChromaDB...")

    vector_store = VectorStore()

    if vector_store.count() == 0:
        raise RuntimeError(
            "Vector database is empty. "
            "Run python -m scripts.index_chunks first."
        )

    print("Stored vectors:", vector_store.count())

    print("\nInitializing BM25...")

    keyword_search = KeywordSearch()

    keyword_search.fit(chunks)

    print("BM25 index initialized.")

    print("\nInitializing hybrid retrieval...")

    hybrid_search = HybridSearch(
        vector_store=vector_store,
        keyword_search=keyword_search
    )

    print("\nInitializing reranker...")

    reranker = Reranker()

    print("\nInitializing Groq generator...")

    generator = Generator()

    pipeline = RAGPipeline(

        hybrid_search=hybrid_search,

        generator=generator,

        reranker=reranker,

        top_k=RETRIEVAL_TOP_K,

        candidate_k=RETRIEVAL_CANDIDATE_K

    )

    print("\nRAG pipeline initialized successfully.")

    return pipeline


def main():

    pipeline = build_pipeline()

    print("\n" + "=" * 60)

    print("ENTERPRISE MULTILINGUAL RAG ASSISTANT")

    print("Ask questions in English or Hindi.")

    print("Type 'exit' to stop.")

    print("=" * 60)

    while True:

        query = input("\nYour question: ").strip()

        if query.lower() == "exit":
            print("Closing RAG assistant.")
            break

        if not query:
            print("Please enter a question.")
            continue

        try:

            result = pipeline.answer(query)

            print("\n" + "=" * 60)

            print("GENERATED ANSWER")

            print("=" * 60)

            print(result["answer"])

            print("\n" + "-" * 60)

            print("SOURCE DOCUMENTS")

            print("-" * 60)

            for source in result["sources"]:

                print(
                    f"\n[{source['citation_id']}] "
                    f"{source['source']}"
                )

                print("Page:", source["page"])

                print("Language:", source["language"])

            print("\nMODEL:", result["model"])

            print("TOKEN USAGE:", result["usage"])

            print(
                "Valid citations:",
                result["valid_citations"]
            )

            print(
                "Invalid citations:",
                result["invalid_citations"]
            )

        except Exception as error:

            print("\nERROR:", error)


if __name__ == "__main__":
    main()
