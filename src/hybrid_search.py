
class HybridSearch:

    def __init__(
        self,
        vector_store,
        keyword_search,
        rrf_k=60
    ):

        self.vector_store = vector_store
        self.keyword_search = keyword_search
        self.rrf_k = rrf_k

    @staticmethod
    def normalize_semantic_result(result):

        metadata = result["metadata"]

        return {
            "chunk_id": result["chunk_id"],
            "text": result["text"],
            "source": metadata["source"],
            "page": metadata["page"],
            "language": metadata["language"],
            "chunk_index": metadata["chunk_index"]
        }

    @staticmethod
    def normalize_keyword_result(result):

        return {
            "chunk_id": result["chunk_id"],
            "text": result["text"],
            "source": result["source"],
            "page": result["page"],
            "language": result["language"],
            "chunk_index": result["chunk_index"]
        }

    def search(self, query, top_k=5, candidate_k=20):

        if not query or not query.strip():
            raise ValueError("Query cannot be empty.")

        if top_k <= 0 or candidate_k <= 0:
            raise ValueError("Retrieval limits must be positive.")

        # 1. Semantic retrieval
        semantic_results = self.vector_store.search(
            query,
            top_k=candidate_k
        )

        # 2. Keyword retrieval
        keyword_results = self.keyword_search.search(
            query,
            top_k=candidate_k
        )

        # 3. Merge rankings using RRF
        fused_documents = {}

        rankings = [
            (
                "semantic",
                semantic_results,
                self.normalize_semantic_result
            ),
            (
                "keyword",
                keyword_results,
                self.normalize_keyword_result
            )
        ]

        for search_name, results, normalize in rankings:

            for rank, result in enumerate(results, start=1):

                document = normalize(result)

                chunk_id = document["chunk_id"]

                if chunk_id not in fused_documents:

                    fused_documents[chunk_id] = {
                        **document,
                        "rrf_score": 0.0,
                        "retrieved_by": []
                    }

                fused_documents[chunk_id]["rrf_score"] += (
                    1.0 / (self.rrf_k + rank)
                )

                fused_documents[chunk_id]["retrieved_by"].append(
                    search_name
                )

        # 4. Sort by combined RRF score
        ranked_documents = sorted(
            fused_documents.values(),
            key=lambda item: item["rrf_score"],
            reverse=True
        )

        # 5. Return final candidates
        return ranked_documents[:top_k]
