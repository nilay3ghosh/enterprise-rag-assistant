
import os
from pathlib import Path

try:
    from dotenv import load_dotenv
except ModuleNotFoundError:
    def load_dotenv(*args, **kwargs):
        return False


# ==================================================
# 1. PROJECT ROOT DIRECTORY
# ==================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Load .env from the project root
ENV_FILE = PROJECT_ROOT / ".env"
load_dotenv(dotenv_path=ENV_FILE)


# ==================================================
# 2. INPUT DIRECTORIES
# ==================================================

PDF_DIR = PROJECT_ROOT / "DATA" / "pdfs"

ENGLISH_PDF_DIR = PDF_DIR / "english"
HINDI_PDF_DIR = PDF_DIR / "hindi"


# ==================================================
# 3. OUTPUT DIRECTORIES
# ==================================================

PROCESSED_DIR = PROJECT_ROOT / "DATA" / "processed"

PAGES_JSONL = PROCESSED_DIR / "pages.jsonl"
CHUNKS_JSONL = PROCESSED_DIR / "chunks.jsonl"


# ==================================================
# 4. VECTOR DATABASE DIRECTORY
# ==================================================

VECTORSTORE_DIR = PROJECT_ROOT / "vectorstore"


# ==================================================
# 5. EMBEDDING MODEL CONFIGURATION
# ==================================================

EMBEDDING_MODEL_NAME = (
    "sentence-transformers/"
    "paraphrase-multilingual-MiniLM-L12-v2"
)

EMBEDDING_DIMENSION = 384

DEVICE = "cpu"

NORMALIZE_EMBEDDINGS = True


# ==================================================
# 6. TEXT CHUNKING CONFIGURATION
# ==================================================

CHUNK_SIZE = 800

CHUNK_OVERLAP = 150


# ==================================================
# 7. LLM CONFIGURATION (GROQ)
# ==================================================

GROQ_API_KEY = os.getenv("GROQ_API_KEY")

GROQ_MODEL = os.getenv("GROQ_MODEL")

GROQ_TEMPERATURE = float(
    os.getenv("GROQ_TEMPERATURE", "0.1")
)

GROQ_MAX_TOKENS = int(
    os.getenv("GROQ_MAX_TOKENS", "2048")
)


# ==================================================
# 8. RETRIEVAL CONFIGURATION
# ==================================================

RETRIEVAL_TOP_K = int(
    os.getenv("RETRIEVAL_TOP_K", "5")
)

RETRIEVAL_CANDIDATE_K = int(
    os.getenv("RETRIEVAL_CANDIDATE_K", "20")
)

# Backward compatibility with existing Day 3 code
TOP_K = RETRIEVAL_TOP_K


# ==================================================
# 9. LLM CONFIGURATION VALIDATION
# ==================================================

def validate_llm_config():
    """Validate the required Groq configuration."""

    if not GROQ_API_KEY:
        raise ValueError(
            "GROQ_API_KEY is missing from the project root .env file."
        )

    if not GROQ_MODEL:
        raise ValueError(
            "GROQ_MODEL is missing from the project root .env file."
        )

    if not 0 <= GROQ_TEMPERATURE <= 2:
        raise ValueError(
            "GROQ_TEMPERATURE must be between 0 and 2."
        )

    if GROQ_MAX_TOKENS <= 0:
        raise ValueError(
            "GROQ_MAX_TOKENS must be positive."
        )


# ==================================================
# 10. RETRIEVAL CONFIGURATION VALIDATION
# ==================================================

def validate_retrieval_config():
    """Validate retrieval parameters."""

    if RETRIEVAL_TOP_K <= 0:
        raise ValueError(
            "RETRIEVAL_TOP_K must be positive."
        )

    if RETRIEVAL_CANDIDATE_K < RETRIEVAL_TOP_K:
        raise ValueError(
            "RETRIEVAL_CANDIDATE_K must be greater than "
            "or equal to RETRIEVAL_TOP_K."
        )


# ==================================================
# 11. CREATE PROJECT DIRECTORIES
# ==================================================

def create_project_directories():
    """Create required project directories if missing."""

    directories = [
        ENGLISH_PDF_DIR,
        HINDI_PDF_DIR,
        PROCESSED_DIR,
        VECTORSTORE_DIR,
    ]

    for directory in directories:
        directory.mkdir(
            parents=True,
            exist_ok=True
        )


# ==================================================
# 12. MAIN EXECUTION
# ==================================================

if __name__ == "__main__":

    create_project_directories()

    print("Project directories are ready.")
    print(f"Project root: {PROJECT_ROOT}")

    print("\nConfiguration loaded successfully.")

    print(f"Embedding model: {EMBEDDING_MODEL_NAME}")
    print(f"Embedding dimension: {EMBEDDING_DIMENSION}")
    print(f"Chunk size: {CHUNK_SIZE}")
    print(f"Chunk overlap: {CHUNK_OVERLAP}")

    print(f"Retrieval TOP_K: {RETRIEVAL_TOP_K}")
    print(f"Retrieval candidate K: {RETRIEVAL_CANDIDATE_K}")

    print(
        "Groq API key:",
        "FOUND" if GROQ_API_KEY else "MISSING"
    )

    print(f"Groq model: {GROQ_MODEL}")
