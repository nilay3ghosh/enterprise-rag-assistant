
# ============================================================
# ENTERPRISE RAG ASSISTANT
# Main Streamlit Application
# ============================================================

# -------------------- STANDARD IMPORTS --------------------

import json
import os
from pathlib import Path

import streamlit as st



# ============================================================
# STEP 1: STREAMLIT PAGE CONFIGURATION
# MUST BE THE FIRST STREAMLIT COMMAND
# ============================================================

st.set_page_config(
    page_title="Enterprise RAG Assistant",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded"
)

try:
    from dotenv import load_dotenv
except ModuleNotFoundError:
    def load_dotenv(*args, **kwargs):
        return False
# ============================================================
# STEP 2: LOAD ENVIRONMENT VARIABLES
# ============================================================

# Load local environment variables
PROJECT_ROOT = Path(__file__).resolve().parent

ENV_FILE = PROJECT_ROOT / ".env"

load_dotenv(
    dotenv_path=ENV_FILE,
    override=False
)

# Load required settings from Streamlit Cloud
cloud_settings = {
    "GROQ_API_KEY": None,
    "GROQ_MODEL": None,
    "GROQ_TEMPERATURE": "0.1",
    "GROQ_MAX_TOKENS": "2048",
    "RETRIEVAL_TOP_K": "5",
    "RETRIEVAL_CANDIDATE_K": "20",
}

for setting, default in cloud_settings.items():

    if not os.getenv(setting):

        try:
            value = st.secrets.get(setting)
        except Exception:
            value = None

        if value is not None:
            os.environ[setting] = str(value)

        elif default is not None:
            os.environ[setting] = default

# Validate essential settings
if not os.getenv("GROQ_API_KEY"):
    st.error("GROQ_API_KEY is missing.")
    st.stop()

if not os.getenv("GROQ_MODEL"):
    st.error("GROQ_MODEL is missing.")
    st.stop()

# ============================================================
# STEP 3: IMPORT PROJECT MODULES
# ============================================================

from src.config import CHUNKS_JSONL

from src.vector_store import VectorStore
from src.keyword_search import KeywordSearch
from src.hybrid_search import HybridSearch
from src.reranker import Reranker
from src.generator import Generator
from src.rag_pipeline import RAGPipeline

from src.pdf_upload_indexer import index_pdf_bytes

# ============================================================
# STEP 4: INITIALIZE RAG PIPELINE
# ============================================================

@st.cache_resource
def initialize_rag():

    # Resolve chunks file path
    chunks_path = Path(CHUNKS_JSONL)

    if not chunks_path.is_absolute():
        chunks_path = PROJECT_ROOT / chunks_path

    if not chunks_path.exists():
        raise FileNotFoundError(
            f"Processed chunks file not found: {chunks_path}"
        )

    # -------------------- LOAD DOCUMENT CHUNKS --------------------

    chunks = []

    with open(
        chunks_path,
        "r",
        encoding="utf-8"
    ) as file:

        for line in file:

            if line.strip():
                chunks.append(json.loads(line))

    if not chunks:
        raise ValueError(
            "No processed document chunks found."
        )

    print(f"Loaded {len(chunks)} document chunks.")

    # -------------------- VECTOR SEARCH --------------------

    vector_store = VectorStore()

    if vector_store.count() == 0:
        raise RuntimeError(
            "Vector database is empty. "
            "Run the ingestion/indexing script first."
        )

    # -------------------- KEYWORD SEARCH --------------------

    keyword_search = KeywordSearch()

    keyword_search.fit(chunks)

    # -------------------- HYBRID SEARCH --------------------

    hybrid_search = HybridSearch(
        vector_store,
        keyword_search
    )

    # -------------------- RERANKER --------------------

    reranker = Reranker()

    # -------------------- LLM GENERATOR --------------------

    generator = Generator()

    # -------------------- COMPLETE RAG PIPELINE --------------------

    pipeline = RAGPipeline(
        hybrid_search=hybrid_search,
        generator=generator,
        reranker=reranker,
        top_k=5,
        candidate_k=20
    )

    return pipeline


# ============================================================
# STEP 5: APPLICATION HEADER
# ============================================================

st.title("📚 Enterprise RAG Assistant")

st.markdown(
    """
    Ask questions about your English and Hindi PDF documents.

    Answers are generated using retrieved document passages,
    with source references to help you verify the information.
    """
)

st.divider()


# ============================================================
# STEP 6: INITIALIZE APPLICATION
# ============================================================

try:

    with st.spinner("Initializing RAG system..."):

        rag_pipeline = initialize_rag()

    st.success("RAG system is ready.")

except Exception as error:

    st.error(
        f"RAG initialization failed: {error}"
    )

    st.stop()

# ============================================================
# ADDITIONAL FEATURE: PDF UPLOAD
# ============================================================

with st.sidebar:

    st.header("📄 Add PDF to Knowledge Base")

    st.write(
        "Upload an English or Hindi PDF and ask "
        "questions about its contents."
    )

    uploaded_pdf = st.file_uploader(
        "Choose a PDF file",
        type=["pdf"],
        key="rag_pdf_uploader"
    )

    pdf_language = st.selectbox(
        "Select PDF language",
        options=["english", "hindi"],
        format_func=lambda x: x.capitalize(),
        key="rag_pdf_language"
    )

    if st.button(
        "➕ Add PDF to Knowledge Base",
        disabled=uploaded_pdf is None,
        use_container_width=True
    ):

        try:

            with st.spinner(
                "Extracting, chunking and indexing PDF..."
            ):

                result = index_pdf_bytes(
                    pdf_bytes=uploaded_pdf.getvalue(),
                    filename=uploaded_pdf.name,
                    language=pdf_language,
                    persist_uploaded_pdf=True
                )

            if result["already_indexed"]:

                st.info(
                    f"{result['filename']} is already indexed."
                )

            else:

                # Clear cached pipeline so BM25 loads
                # the newly appended chunks.
                initialize_rag.clear()

                st.session_state["pdf_upload_notice"] = (
                    f"Successfully indexed {result['filename']}. "
                    f"{result['chunks']} chunks added."
                )

                # Rebuild pipeline on the next Streamlit run.
                st.rerun()

        except Exception as error:

            st.error(
                f"PDF processing failed: {error}"
            )


# Display success message after pipeline refresh
if "pdf_upload_notice" in st.session_state:

    st.success(
        st.session_state.pop("pdf_upload_notice")
    )



# ============================================================
# STEP 7: USER QUESTION INPUT
# ============================================================

query = st.text_area(
    "Enter your question",

    placeholder=(
        "Example: What are the eligibility criteria?\n"
        "उदाहरण: पात्रता मानदंड क्या हैं?"
    ),

    height=110
)


# ============================================================
# STEP 8: GENERATE ANSWER
# ============================================================

if st.button(
    "Get Answer",
    type="primary"
):

    if not query.strip():

        st.warning(
            "Please enter a question."
        )

    else:

        try:

            with st.spinner(
                "Searching documents and generating answer..."
            ):

                result = rag_pipeline.answer(
                    query.strip()
                )

            # -------------------- DISPLAY ANSWER --------------------

            st.subheader("Answer")

            st.markdown(
                result.get(
                    "answer",
                    "No answer was generated."
                )
            )

            # -------------------- DISPLAY SOURCES --------------------

            st.subheader("Sources")

            sources = result.get(
                "sources",
                []
            )

            if sources:

                for index, source in enumerate(
                    sources,
                    start=1
                ):

                    source_name = source.get(
                        "source",
                        "Unknown"
                    )

                    page_number = source.get(
                        "page",
                        "N/A"
                    )

                    with st.expander(
                        f"Source {index}: "
                        f"{source_name} "
                        f"(Page {page_number})"
                    ):

                        st.write(
                            "Language:",
                            source.get(
                                "language",
                                "Unknown"
                            )
                        )

                        st.write(
                            "Source ID:",
                            source.get(
                                "citation_id",
                                "N/A"
                            )
                        )

                        st.write(
                            source.get(
                                "text",
                                ""
                            )
                        )

            else:

                st.info(
                    "No supporting sources were returned."
                )

            # -------------------- TECHNICAL DETAILS --------------------

            with st.expander("Technical details"):

                st.write(
                    "Retrieved documents:",
                    result.get(
                        "retrieved_count",
                        0
                    )
                )

                st.write(
                    "Model:",
                    result.get(
                        "model",
                        "Unknown"
                    )
                )

                st.write(
                    "Token usage:",
                    result.get(
                        "usage",
                        {}
                    )
                )

                st.write(
                    "Valid citations:",
                    result.get(
                        "valid_citations",
                        []
                    )
                )

                st.write(
                    "Invalid citations:",
                    result.get(
                        "invalid_citations",
                        []
                    )
                )

        except Exception as error:

            st.error(
                f"An error occurred: {error}"
            )


# ============================================================
# STEP 9: FOOTER
# ============================================================

st.divider()

st.caption(
    "Enterprise RAG Assistant | "
    "Multilingual PDF Question Answering"
)
