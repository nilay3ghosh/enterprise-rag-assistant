
from typing import List, Dict
from pathlib import Path

from pathlib import Path


def normalize_source_list(sources):
    """
    Convert benchmark source entries into normalized filenames.

    Supports:
    1. ["report.pdf"]
    2. [{"source": "report.pdf", "page": 4}]
    3. [{"metadata": {"source": "report.pdf"}}]
    """

    if sources is None:
        return []

    # Handle a single source dictionary
    if isinstance(sources, dict):
        sources = [sources]

    if isinstance(sources, str):
        sources = [sources]

    normalized = []

    for source in sources:

        if isinstance(source, dict):

            metadata = source.get("metadata") or {}

            filename = (
                source.get("source")
                or source.get("file_name")
                or source.get("filename")
                or metadata.get("source")
                or metadata.get("file_name")
                or metadata.get("filename")
            )

            if not filename:
                raise ValueError(
                    f"Cannot identify source in benchmark entry: {source}"
                )

        else:
            filename = source

        filename = Path(
            str(filename).replace("\\", "/")
        ).name

        normalized.append(filename)

    return normalized


def recall_at_k(
    retrieved_sources: List[str],
    relevant_sources: List[str],
    k: int = 5
) -> float:
    if not relevant_sources:
        return 0.0

    retrieved = set(retrieved_sources[:k])
    relevant = set(relevant_sources)

    return len(retrieved & relevant) / len(relevant)


def precision_at_k(
    retrieved_sources: List[str],
    relevant_sources: List[str],
    k: int = 5
) -> float:
    if k <= 0:
        raise ValueError("k must be greater than zero")

    if not retrieved_sources:
        return 0.0

    retrieved = retrieved_sources[:k]
    relevant = set(relevant_sources)

    hits = sum(
        1 for source in retrieved
        if source in relevant
    )

    return hits / len(retrieved)


def reciprocal_rank(
    retrieved_sources: List[str],
    relevant_sources: List[str]
) -> float:
    relevant = set(relevant_sources)

    for rank, source in enumerate(retrieved_sources, start=1):
        if source in relevant:
            return 1.0 / rank

    return 0.0

def extract_source_name(document):
    """
    Extract source filename from either supported document format.

    Format 1:
        {"source": "report.pdf", "text": "..."}

    Format 2:
        {"metadata": {"source": "report.pdf"}, "text": "..."}
    """

    if not isinstance(document, dict):
        raise TypeError(
            f"Expected document dictionary, got {type(document).__name__}"
        )

    metadata = document.get("metadata") or {}

    source = (
        document.get("source")
        or metadata.get("source")
        or metadata.get("file_name")
        or metadata.get("filename")
    )

    if not source:
        raise ValueError(
            f"Document has no source filename. "
            f"Available keys: {list(document.keys())}"
        )

    # Normalize full paths to filenames
    return Path(str(source).replace("\\", "/")).name


def evaluate_retrieval(
    benchmark: List[Dict],
    search_function,
    k: int = 5
) -> Dict:
    results = []

    for item in benchmark:
        query = item["query"]
        relevant_sources = normalize_source_list(
    item["relevant_sources"]
)

        retrieved_documents = search_function(query, k)

        retrieved_sources = [
            extract_source_name(doc)
            for doc in retrieved_documents
        ]

        results.append({
            "query": query,
            "language": item.get("language", "unknown"),
            "recall_at_k": recall_at_k(
                retrieved_sources, relevant_sources, k
            ),
            "precision_at_k": precision_at_k(
                retrieved_sources, relevant_sources, k
            ),
            "reciprocal_rank": reciprocal_rank(
                retrieved_sources, relevant_sources
            )
        })

    if not results:
        return {
            "total_queries": 0,
            "recall_at_k": 0.0,
            "precision_at_k": 0.0,
            "mrr": 0.0,
            "details": []
        }

    count = len(results)

    return {
        "total_queries": count,
        "recall_at_k": sum(
            row["recall_at_k"] for row in results
        ) / count,
        "precision_at_k": sum(
            row["precision_at_k"] for row in results
        ) / count,
        "mrr": sum(
            row["reciprocal_rank"] for row in results
        ) / count,
        "details": results
    }
