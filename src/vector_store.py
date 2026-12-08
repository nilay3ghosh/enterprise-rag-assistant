
import chromadb

from src.config import (
    VECTORSTORE_DIR,
    EMBEDDING_DIMENSION
)

from src.embeddings import EmbeddingModel


class VectorStore:

    def __init__(self, collection_name="enterprise_rag"):

        self.client = chromadb.PersistentClient(
            path=str(VECTORSTORE_DIR)
        )

        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={
                "description": "Multilingual Enterprise RAG",
                "hnsw:space": "cosine"
            }
        )

        self.embedding_model = EmbeddingModel()

    def add_documents(self, chunks, batch_size=64):

        if not chunks:
            return 0

        total_inserted = 0

        for start in range(0, len(chunks), batch_size):

            batch = chunks[start:start + batch_size]

            texts = [item["text"] for item in batch]

            ids = [item["chunk_id"] for item in batch]

            metadata = [
                {
                    "source": str(item["source"]),
                    "page": int(item["page"]),
                    "language": str(item["language"]),
                    "chunk_index": int(item["chunk_index"])
                }
                for item in batch
            ]

            embeddings = self.embedding_model.embed_texts(texts)

            if embeddings.shape != (
                len(batch),
                EMBEDDING_DIMENSION
            ):
                raise ValueError("Invalid embedding matrix shape.")

            self.collection.upsert(
                ids=ids,
                documents=texts,
                embeddings=embeddings.tolist(),
                metadatas=metadata
            )

            total_inserted += len(batch)

        return total_inserted

    def search(self, query, top_k=5):

        if not query or not query.strip():
            raise ValueError("Query cannot be empty.")

        if top_k <= 0:
            raise ValueError("top_k must be positive.")

        query_embedding = self.embedding_model.embed_query(query)

        # Check whether the collection contains documents
        collection_count = self.collection.count()

        if collection_count == 0:
            return []

        # Perform similarity search
        results = self.collection.query(
            query_embeddings=[query_embedding.tolist()],
            n_results=min(top_k, collection_count)
        )

        documents = []

        if not results["ids"]:
            return documents

        for i, chunk_id in enumerate(results["ids"][0]):

            documents.append({

                "chunk_id": chunk_id,

                "text": results["documents"][0][i],

                "metadata": results["metadatas"][0][i],

                "distance": results["distances"][0][i]

            })

        return documents

    def count(self):

        return self.collection.count()

    def delete_collection(self):

        self.client.delete_collection(
            name=self.collection.name
        )


if __name__ == "__main__":

    store = VectorStore()

    print("ChromaDB initialized successfully.")

    print("Stored documents:", store.count())
