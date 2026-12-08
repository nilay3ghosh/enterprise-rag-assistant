
from sentence_transformers import CrossEncoder


class Reranker:

    def __init__(
        self,
        model_name=(
            "cross-encoder/"
            "mmarco-mMiniLMv2-L12-H384-v1"
        )
    ):

        self.model_name = model_name
        self.model = None

    def load_model(self):

        if self.model is None:

            print("Loading cross-encoder reranker...")

            self.model = CrossEncoder(
                self.model_name,
                max_length=512,
                device="cpu"
            )

            print("Reranker loaded.")

    def rerank(self, query, documents, top_k=5):

        if not query or not query.strip():
            raise ValueError("Query cannot be empty.")

        if top_k <= 0:
            raise ValueError("top_k must be positive.")

        if not documents:
            return []

        self.load_model()

        pairs = [
            [query, document["text"]]
            for document in documents
        ]

        scores = self.model.predict(
            pairs,
            batch_size=8,
            show_progress_bar=False
        )

        reranked_documents = []

        for document, score in zip(documents, scores):

            result = document.copy()

            result["reranker_score"] = float(score)

            reranked_documents.append(result)

        reranked_documents.sort(
            key=lambda item: item["reranker_score"],
            reverse=True
        )

        return reranked_documents[:top_k]


if __name__ == "__main__":

    reranker = Reranker()

    sample_documents = [
        {
            "chunk_id": "1",
            "text": "Machine learning is a branch of AI.",
            "source": "ai.pdf",
            "page": 1
        },
        {
            "chunk_id": "2",
            "text": "Deep learning uses neural networks.",
            "source": "dl.pdf",
            "page": 4
        }
    ]

    query = "What is machine learning?"

    results = reranker.rerank(
        query,
        sample_documents,
        top_k=2
    )

    for result in results:

        print("\nChunk:", result["chunk_id"])

        print("Reranker score:", result["reranker_score"])

        print("Text:", result["text"])
