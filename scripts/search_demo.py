
import json

from src.config import CHUNKS_JSONL
from src.vector_store import VectorStore
from src.keyword_search import KeywordSearch
from src.hybrid_search import HybridSearch
from src.reranker import Reranker


def load_chunks():

    chunks = []

    with open(
        CHUNKS_JSONL,
        "r",
        encoding="utf-8"
    ) as file:

        for line in file:

            if line.strip():
                chunks.append(json.loads(line))

    return chunks


def main():

    print("Loading document chunks...")

    chunks = load_chunks()

    if not chunks:
        raise ValueError("No chunks found.")

    print("Loaded chunks:", len(chunks))

    print("\nInitializing vector database...")

    vector_store = VectorStore()

    print("Initializing BM25...")

    keyword_search = KeywordSearch()

    keyword_search.fit(chunks)

    hybrid_search = HybridSearch(
        vector_store=vector_store,
        keyword_search=keyword_search
    )

    print("\nInitializing reranker...")

    reranker = Reranker()

    while True:

        query = input(
            "\nEnter your question (or type exit): "
        ).strip()

        if query.lower() == "exit":
            break

        if not query:
            print("Please enter a valid question.")
            continue

        try:

            print("\nPerforming hybrid retrieval...")

            candidates = hybrid_search.search(
                query=query,
                top_k=10,
                candidate_k=20
            )

            if not candidates:
                print("No relevant documents retrieved.")
                continue

            print("Candidates retrieved:", len(candidates))

            results = reranker.rerank(
                query=query,
                documents=candidates,
                top_k=5
            )

            print("\nFINAL RERANKED RESULTS")

            for rank, result in enumerate(results, 1):

                print("\n" + "=" * 60)

                print("Rank:", rank)

                print("Source:", result["source"])

                print("Page:", result["page"])

                print("Language:", result["language"])

                print(
                    "RRF Score:",
                    round(result["rrf_score"], 6)
                )

                print(
                    "Reranker Score:",
                    round(result["reranker_score"], 4)
                )

                print(
                    "Retrieved By:",
                    result["retrieved_by"]
                )

                print("\nText:")

                print(result["text"])

        except Exception as error:

            print("\nRetrieval error:", error)


if __name__ == "__main__":
    main()
