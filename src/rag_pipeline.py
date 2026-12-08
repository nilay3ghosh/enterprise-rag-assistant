
from src.citation_validator import validate_citations


class RAGPipeline:

    def __init__(
        self,
        hybrid_search,
        generator,
        reranker=None,
        top_k=5,
        candidate_k=20
    ):

        self.hybrid_search = hybrid_search
        self.generator = generator
        self.reranker = reranker
        self.top_k = top_k
        self.candidate_k = candidate_k

    def answer(self, query):

        if not query or not query.strip():
            raise ValueError("Question cannot be empty.")

        # STEP 1: Hybrid retrieval
        retrieved_documents = self.hybrid_search.search(
            query=query,
            top_k=self.candidate_k,
            candidate_k=self.candidate_k
        )

        if not retrieved_documents:

            return {
                "answer": (
                    "The available documents do not contain "
                    "sufficient information to answer "
                    "this question."
                ),
                "sources": [],
                "retrieved_count": 0,
                "model": None,
                "usage": None,
                "valid_citations": [],
                "invalid_citations": [],
                "has_citation": False
            }

        # STEP 2: Reranking
        if self.reranker is not None:

            final_documents = self.reranker.rerank(
                query=query,
                documents=retrieved_documents,
                top_k=self.top_k
            )

        else:

            final_documents = retrieved_documents[:self.top_k]

        if not final_documents:

            return {
                "answer": "No usable document passages were found.",
                "sources": [],
                "retrieved_count": 0,
                "model": None,
                "usage": None,
                "valid_citations": [],
                "invalid_citations": [],
                "has_citation": False
            }

        # STEP 3: Generate answer
        # IMPORTANT: Generator expects 'question', not 'query'.
        generation_result = self.generator.generate_answer(
            question=query,
            documents=final_documents
        )

        generated_answer = generation_result["answer"]

        # STEP 4: Validate citations
        citation_result = validate_citations(
            generated_answer,
            final_documents
        )

        # STEP 5: Prepare source information
        sources = []

        for index, document in enumerate(
            final_documents,
            start=1
        ):

            sources.append({

                "citation_id": f"S{index}",

                "source": document.get("source"),

                "page": document.get("page"),

                "language": document.get("language"),

                "chunk_id": document.get("chunk_id"),

                "text": document.get("text", ""),

                "rrf_score": document.get("rrf_score"),

                "reranker_score": document.get(
                    "reranker_score"
                )

            })

        # STEP 6: Return final result
        return {

            "answer": citation_result["answer"],

            "sources": sources,

            "retrieved_count": len(final_documents),

            "model": generation_result["model"],

            "usage": generation_result["usage"],

            "valid_citations": citation_result["valid_citations"],

            "invalid_citations": citation_result["invalid_citations"],

            "has_citation": citation_result["has_citation"]

        }
