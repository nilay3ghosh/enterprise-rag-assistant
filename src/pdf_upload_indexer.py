
"""
PDF Upload and Indexing Module

Features:
1. Index PDFs uploaded through Streamlit.
2. Index PDFs added manually to DATA/pdfs.
3. Add extracted chunks to the existing ChromaDB collection.
4. Append compatible records to existing chunks.jsonl.
5. Prevent duplicate indexing using SHA-256.
"""

import os
import re
import json
import hashlib

from pathlib import Path

import fitz
import chromadb

import src.config as config

from sentence_transformers import SentenceTransformer


# ============================================================
# PROJECT PATHS AND CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

CHUNKS_PATH = Path(config.CHUNKS_JSONL)

if not CHUNKS_PATH.is_absolute():
    CHUNKS_PATH = ROOT / CHUNKS_PATH

VECTORSTORE_DIR = Path(
    getattr(
        config,
        "VECTORSTORE_DIR",
        getattr(
            config,
            "VECTOR_STORE_DIR",
            ROOT / "vectorstore"
        )
    )
)

if not VECTORSTORE_DIR.is_absolute():
    VECTORSTORE_DIR = ROOT / VECTORSTORE_DIR

# Change this only if your existing vector store uses
# a different embedding model.
EMBEDDING_MODEL_NAME = os.getenv(
    "EMBEDDING_MODEL_NAME",
    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
)

COLLECTION_NAME = (
    os.getenv("CHROMA_COLLECTION_NAME")
    or getattr(config, "COLLECTION_NAME", "enterprise_rag")
)

CHUNK_SIZE = int(
    getattr(config, "CHUNK_SIZE", 800)
)

CHUNK_OVERLAP = int(
    getattr(
        config,
        "CHUNK_OVERLAP",
        getattr(config, "CHUNK_OVERLAP_SIZE", 150)
    )
)

UPLOAD_DIR = ROOT / "DATA" / "uploads"

MANIFEST_PATH = (
    ROOT / "DATA" / "processed" / "upload_manifest.json"
)

MAX_PDF_SIZE = 20 * 1024 * 1024  # 20 MB


# ============================================================
# MODEL CACHE
# ============================================================

_EMBEDDING_MODEL = None


def get_embedding_model():
    """Load the existing multilingual embedding model once."""

    global _EMBEDDING_MODEL

    if _EMBEDDING_MODEL is None:

        print("Loading PDF upload embedding model...")

        _EMBEDDING_MODEL = SentenceTransformer(
            EMBEDDING_MODEL_NAME,
            device=os.getenv("EMBEDDING_DEVICE", "cpu")
        )

    return _EMBEDDING_MODEL


# ============================================================
# DOCUMENT UTILITIES
# ============================================================

def calculate_file_hash(pdf_bytes):
    """Generate a unique SHA-256 fingerprint."""

    return hashlib.sha256(pdf_bytes).hexdigest()


def load_manifest():
    """Load previously indexed PDF fingerprints."""

    if not MANIFEST_PATH.exists():
        return {}

    try:
        with open(
            MANIFEST_PATH,
            "r",
            encoding="utf-8"
        ) as file:

            return json.load(file)

    except (json.JSONDecodeError, OSError):
        raise RuntimeError(
            "Upload manifest is damaged or unreadable. "
            "Do not delete it blindly; inspect the file first."
        )


def save_manifest(manifest):
    """Save manifest atomically."""

    MANIFEST_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    temporary_path = MANIFEST_PATH.with_suffix(".tmp")

    with open(
        temporary_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            manifest,
            file,
            indent=4,
            ensure_ascii=False
        )

    temporary_path.replace(MANIFEST_PATH)


def clean_text(text):
    """Basic whitespace normalization."""

    text = text.replace("\x00", " ")

    text = re.sub(
        r"[ \t]+",
        " ",
        text
    )

    text = re.sub(
        r"\n{3,}",
        "\n\n",
        text
    )

    return text.strip()


def split_into_chunks(
    text,
    chunk_size=CHUNK_SIZE,
    overlap=CHUNK_OVERLAP
):
    """
    Character-based overlapping chunking.

    Uses the existing project's intended defaults:
    800 characters and 150 characters overlap.
    """

    if chunk_size <= 0:
        raise ValueError("Chunk size must be positive.")

    if overlap < 0 or overlap >= chunk_size:
        raise ValueError(
            "Overlap must be non-negative and smaller than chunk size."
        )

    chunks = []

    start = 0

    while start < len(text):

        end = min(
            start + chunk_size,
            len(text)
        )

        # Prefer a nearby word boundary
        if end < len(text):

            boundary = text.rfind(
                " ",
                start,
                end
            )

            if boundary > start + int(chunk_size * 0.7):
                end = boundary

        chunk = text[start:end].strip()

        if chunk:
            chunks.append(chunk)

        if end >= len(text):
            break

        next_start = end - overlap

        start = max(
            next_start,
            start + 1
        )

    return chunks


def extract_pdf_pages(pdf_bytes):
    """
    Extract selectable text from each PDF page.

    Scanned image-only PDFs are not supported by this
    prototype because OCR has not been implemented.
    """

    pages = []

    try:

        with fitz.open(
            stream=pdf_bytes,
            filetype="pdf"
        ) as pdf:

            if pdf.is_encrypted:
                raise ValueError(
                    "Password-protected PDFs are not supported."
                )

            if len(pdf) == 0:
                raise ValueError("The PDF has no pages.")

            for page_index, page in enumerate(pdf):

                text = clean_text(
                    page.get_text("text")
                )

                if text:
                    pages.append({
                        "page": page_index + 1,
                        "text": text
                    })

    except ValueError:
        raise

    except Exception as error:

        raise ValueError(
            f"Unable to read this PDF: {error}"
        ) from error

    if not pages:
        raise ValueError(
            "No selectable text found. "
            "This may be a scanned/image-only PDF. "
            "This prototype does not include OCR."
        )

    return pages


# ============================================================
# CHROMADB CONNECTION
# ============================================================

def get_existing_collection():
    """
    Connect to the existing persistent ChromaDB collection.
    Do not create a different collection accidentally.
    """

    if not VECTORSTORE_DIR.exists():
        raise FileNotFoundError(
            f"Vectorstore not found: {VECTORSTORE_DIR}"
        )

    client = chromadb.PersistentClient(
        path=str(VECTORSTORE_DIR)
    )

    available = client.list_collections()

    names = [
        item.name if hasattr(item, "name") else str(item)
        for item in available
    ]

    if COLLECTION_NAME in names:

        name = COLLECTION_NAME

    elif len(names) == 1:

        # Use the only existing collection if its name
        # differs from the default.
        name = names[0]

    else:

        raise RuntimeError(
            "Could not identify the existing ChromaDB collection. "
            f"Configured name: {COLLECTION_NAME}. "
            f"Available collections: {names}"
        )

    return client.get_collection(name=name)


# ============================================================
# MAIN INDEXING FUNCTION
# ============================================================

def index_pdf_bytes(
    pdf_bytes,
    filename,
    language="english",
    persist_uploaded_pdf=True
):
    """
    Process and index a PDF into the existing RAG system.

    Parameters:
        pdf_bytes: PDF binary data.
        filename: Original PDF filename.
        language: english or hindi.
        persist_uploaded_pdf: Save uploaded PDF locally.

    Returns:
        Dictionary with indexing information.
    """

    if not pdf_bytes:
        raise ValueError("Uploaded PDF is empty.")

    if len(pdf_bytes) > MAX_PDF_SIZE:
        raise ValueError("Maximum PDF size is 20 MB.")

    if b"%PDF" not in pdf_bytes[:1024]:
        raise ValueError("The uploaded file is not a valid PDF.")

    language = str(language).lower().strip()

    if language not in {"english", "hindi"}:
        raise ValueError(
            "Language must be english or hindi."
        )

    # Prevent directory traversal through filenames.
    filename = Path(filename).name

    if not filename.lower().endswith(".pdf"):
        raise ValueError("Only PDF files are supported.")

    file_hash = calculate_file_hash(pdf_bytes)

    manifest = load_manifest()

    # Prevent duplicate indexing
    if file_hash in manifest:

        previous = manifest[file_hash]

        return {
            "already_indexed": True,
            "filename": previous["filename"],
            "chunks": previous["chunks"],
            "message": "This PDF has already been indexed."
        }

    # --------------------------------------------------------
    # STEP 1: EXTRACT PDF TEXT
    # --------------------------------------------------------

    pages = extract_pdf_pages(pdf_bytes)

    # --------------------------------------------------------
    # STEP 2: CREATE CHUNKS
    # --------------------------------------------------------

    records = []

    for page_data in pages:

        page_number = page_data["page"]

        page_chunks = split_into_chunks(
            page_data["text"]
        )

        for chunk_index, chunk_text in enumerate(
            page_chunks,
            start=1
        ):

            chunk_id = (
                f"pdf_{file_hash[:16]}_"
                f"p{page_number}_c{chunk_index}"
            )

            metadata = {
                "source": filename,
                "page": page_number,
                "language": language,
                "chunk_id": chunk_id,
                "chunk_index": chunk_index
            }

            # Both top-level and nested metadata are retained
            # for compatibility with existing project formats.
            records.append({
                "chunk_id": chunk_id,
                "chunk_index": chunk_index,
                "source": filename,
                "page": page_number,
                "language": language,
                "text": chunk_text,
                "metadata": metadata
            })

    if not records:
        raise ValueError("No usable text chunks were created.")

    # --------------------------------------------------------
    # STEP 3: GENERATE EMBEDDINGS
    # --------------------------------------------------------

    model = get_embedding_model()

    texts = [
        record["text"]
        for record in records
    ]

    embeddings = model.encode(
        texts,
        batch_size=16,
        show_progress_bar=False,
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    # --------------------------------------------------------
    # STEP 4: ADD TO EXISTING CHROMADB COLLECTION
    # --------------------------------------------------------

    collection = get_existing_collection()

    ids = [
        record["chunk_id"]
        for record in records
    ]

    documents = texts

    metadatas = [
        {
            "source": record["source"],
            "page": record["page"],
            "language": record["language"],
            "chunk_id": record["chunk_id"],
             "chunk_index": record['chunk_index']
        }
        for record in records
    ]

    collection.upsert(
        ids=ids,
        documents=documents,
        metadatas=metadatas,
        embeddings=embeddings.tolist()
    )

    # --------------------------------------------------------
    # STEP 5: APPEND TO EXISTING CHUNKS JSONL
    # --------------------------------------------------------

    CHUNKS_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(
        CHUNKS_PATH,
        "a",
        encoding="utf-8"
    ) as file:

        for record in records:

            file.write(
                json.dumps(
                    record,
                    ensure_ascii=False
                )
                + "\n"
            )

    # --------------------------------------------------------
    # STEP 6: SAVE UPLOADED PDF LOCALLY
    # --------------------------------------------------------

    saved_path = None

    if persist_uploaded_pdf:

        UPLOAD_DIR.mkdir(
            parents=True,
            exist_ok=True
        )

        saved_path = (
            UPLOAD_DIR
            / f"{file_hash[:12]}_{filename}"
        )

        saved_path.write_bytes(pdf_bytes)

    # --------------------------------------------------------
    # STEP 7: UPDATE MANIFEST
    # --------------------------------------------------------

    manifest[file_hash] = {
        "filename": filename,
        "language": language,
        "pages": len(pages),
        "chunks": len(records),
        "saved_path": (
            str(saved_path.relative_to(ROOT))
            if saved_path
            else None
        )
    }

    save_manifest(manifest)

    return {
        "already_indexed": False,
        "filename": filename,
        "pages": len(pages),
        "chunks": len(records),
        "language": language,
        "message": "PDF indexed successfully."
    }


# ============================================================
# FILE-BASED INDEXING FOR DATASET PDFS
# ============================================================

def index_pdf_file(
    pdf_path,
    language="english"
):
    """Index an existing PDF from the DATA directory."""

    pdf_path = Path(pdf_path)

    if not pdf_path.exists():
        raise FileNotFoundError(
            f"PDF not found: {pdf_path}"
        )

    return index_pdf_bytes(
        pdf_bytes=pdf_path.read_bytes(),
        filename=pdf_path.name,
        language=language,
        persist_uploaded_pdf=False
    )
