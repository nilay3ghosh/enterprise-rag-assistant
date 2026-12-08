
from sentence_transformers import SentenceTransformer

from src.config import (
    EMBEDDING_MODEL_NAME,
    EMBEDDING_DIMENSION,
    DEVICE,
    NORMALIZE_EMBEDDINGS
)


class EmbeddingModel:

    def __init__(self):

        print("Loading embedding model...")

        self.model = SentenceTransformer(
            EMBEDDING_MODEL_NAME,
            device=DEVICE
        )

        print("Embedding model loaded successfully.")

    def embed_texts(self, texts):

        if not texts:
            return []

        embeddings = self.model.encode(
            texts,
            batch_size=16,
            show_progress_bar=True,
            convert_to_numpy=True,
            normalize_embeddings=NORMALIZE_EMBEDDINGS
        )

        if embeddings.shape[1] != EMBEDDING_DIMENSION:
            raise ValueError(
                f"Expected {EMBEDDING_DIMENSION} dimensions, "
                f"got {embeddings.shape[1]}"
            )

        return embeddings

    def embed_query(self, query):

        if not query or not query.strip():
            raise ValueError("Query cannot be empty.")

        embedding = self.model.encode(
            query,
            convert_to_numpy=True,
            normalize_embeddings=NORMALIZE_EMBEDDINGS
        )

        if len(embedding) != EMBEDDING_DIMENSION:
            raise ValueError("Invalid embedding dimension.")

        return embedding


if __name__ == "__main__":

    embedding_model = EmbeddingModel()

    sentences = [
        "Artificial intelligence is changing the world.",
        "AI is transforming our society.",
        "कृत्रिम बुद्धिमत्ता दुनिया को बदल रही है।"
    ]

    vectors = embedding_model.embed_texts(sentences)

    print("\nEmbedding shape:", vectors.shape)

    print(
        "English query vector shape:",
        embedding_model.embed_query(
            "What is artificial intelligence?"
        ).shape
    )

    print(
        "Hindi query vector shape:",
        embedding_model.embed_query(
            "कृत्रिम बुद्धिमत्ता क्या है?"
        ).shape
    )
