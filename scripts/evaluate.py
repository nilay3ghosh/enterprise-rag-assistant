
import json

from src.config import CHUNKS_JSONL
from src.vector_store import VectorStore
from src.keyword_search import KeywordSearch
from src.hybrid_search import HybridSearch
from src.evaluation import evaluate_retrieval


BENCHMARK_PATH = (
    CHUNKS_JSONL.parent / "retrieval_benchmark.json"
)


def load_jsonl(path):
    documents = []

    with open(path, "r", encoding="utf-8") as file:
        for line in file:
            if line.strip():
                documents.append(json.loads(line))

    return documents


def main():
    with open(
        BENCHMARK_PATH,
        "r",
        encoding="utf-8"
    ) as file:
        benchmark = json.load(file)

    chunks = load_jsonl(CHUNKS_JSONL)

    vector_store = VectorStore()

    keyword_search = KeywordSearch()
    keyword_search.fit(chunks)

    hybrid_search = HybridSearch(
        vector_store,
        keyword_search
    )

    def search_function(query, k):
        return hybrid_search.search(
            query=query,
            top_k=k,
            candidate_k=max(k, 20)
        )

    metrics = evaluate_retrieval(
        benchmark=benchmark,
        search_function=search_function,
        k=5
    )

    print("\n===== RETRIEVAL EVALUATION =====")
    print(f"Queries: {metrics['total_queries']}")
    print(f"Recall@5: {metrics['recall_at_k']:.4f}")
    print(f"Precision@5: {metrics['precision_at_k']:.4f}")
    print(f"MRR: {metrics['mrr']:.4f}")

    print("\n===== PER-QUERY RESULTS =====")

    for row in metrics["details"]:
        print(f"\nQuery: {row['query']}")
        print(f"Language: {row['language']}")
        print(f"Recall@5: {row['recall_at_k']:.4f}")
        print(f"Precision@5: {row['precision_at_k']:.4f}")
        print(f"Reciprocal Rank: {row['reciprocal_rank']:.4f}")


if __name__ == "__main__":
    main()
