
import re
import unicodedata

from rank_bm25 import BM25Okapi


class KeywordSearch:

    def __init__(self):

        self.documents = []
        self.bm25 = None

    # ==========================================
    # 1. TEXT TOKENIZATION
    # ==========================================

    @staticmethod
    def tokenize(text):

        if not isinstance(text, str):
            raise TypeError("Text must be a string.")

        # Normalize Unicode representation
        text = unicodedata.normalize("NFC", text.lower())

        # Extract English words, numbers and Hindi words
        tokens = re.findall(
            r"[a-z0-9]+|[\u0900-\u097F]+",
            text
        )

        return tokens

    # ==========================================
    # 2. BUILD BM25 INDEX
    # ==========================================

    def fit(self, chunks):

        if not chunks:
            raise ValueError("No chunks provided.")

        self.documents = chunks

        # Tokenize every document
        tokenized_documents = [
            self.tokenize(chunk["text"])
            for chunk in chunks
        ]

        # Initialize BM25
        self.bm25 = BM25Okapi(
            tokenized_documents
        )

    # ==========================================
    # 3. KEYWORD SEARCH
    # ==========================================

    def search(self, query, top_k=5):

        if self.bm25 is None:
            raise RuntimeError(
                "BM25 index is not initialized. Call fit() first."
            )

        if not isinstance(query, str) or not query.strip():
            raise ValueError("Query cannot be empty.")

        if top_k <= 0:
            raise ValueError("top_k must be positive.")

        # Tokenize search query
        tokens = self.tokenize(query)

        if not tokens:
            return []

        # Calculate BM25 relevance scores
        scores = self.bm25.get_scores(tokens)

        # Rank documents by score (highest first)
        ranked_indices = sorted(
            range(len(scores)),
            key=lambda i: scores[i],
            reverse=True
        )

        results = []

        for index in ranked_indices:

            # Ignore documents with zero or negative relevance
            if scores[index] <= 0:
                continue

            result = self.documents[index].copy()

            result["bm25_score"] = float(scores[index])

            results.append(result)

            if len(results) >= top_k:
                break

        return results


# ==========================================
# 4. TESTING
# ==========================================

if __name__ == "__main__":

    sample_documents = [

        {
            "chunk_id": "1",
            "text": "Article 21 protects life and personal liberty.",
            "source": "constitution.pdf",
            "page": 5,
            "language": "english"
        },

        {
            "chunk_id": "2",
            "text": "Fundamental rights are protected by the Constitution.",
            "source": "rights.pdf",
            "page": 8,
            "language": "english"
        },

        {
            "chunk_id": "3",
            "text": "अनुच्छेद 21 जीवन और व्यक्तिगत स्वतंत्रता की रक्षा करता है।",
            "source": "constitution_hindi.pdf",
            "page": 5,
            "language": "hindi"
        }

    ]

    search_engine = KeywordSearch()

    search_engine.fit(sample_documents)

    # English search
    print("\n========== ENGLISH SEARCH ==========")

    results = search_engine.search(
        "Article 21",
        top_k=3
    )

    for result in results:

        print("\nChunk:", result["chunk_id"])
        print("Score:", result["bm25_score"])
        print("Text:", result["text"])

    # Hindi search
    print("\n========== HINDI SEARCH ==========")

    results = search_engine.search(
        "अनुच्छेद 21",
        top_k=3
    )

    for result in results:

        print("\nChunk:", result["chunk_id"])
        print("Score:", result["bm25_score"])
        print("Text:", result["text"])

    # Hindi tokenization test
    print("\n========== TOKENIZATION TEST ==========")

    hindi_tokens = KeywordSearch.tokenize(
        "भारत एक सुंदर देश है"
    )

    print("Hindi tokens:", hindi_tokens)
