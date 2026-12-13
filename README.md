# 📚 Multilingual Enterprise RAG Assistant

**An AI-powered document question-answering system using Retrieval-Augmented Generation (RAG), supporting English and Hindi PDF documents.**

## 🚀 Project Overview

The Multilingual Enterprise RAG Assistant enables users to interact with PDF documents through natural-language questions. It retrieves relevant information from uploaded documents and uses a Large Language Model (LLM) to generate context-grounded answers with source and page citations.

The project combines semantic search, keyword-based retrieval, hybrid search, and Cross-Encoder reranking to improve document retrieval and answer relevance.

## ✨ Key Features

- **Multilingual Question Answering:** Supports English and Hindi PDF documents.
- **PDF Ingestion:** Extracts text from PDF documents using PyMuPDF.
- **Text Processing:** Cleans and splits extracted text into overlapping chunks.
- **Semantic Search:** Generates multilingual text embeddings using Sentence Transformers.
- **Vector Database:** Stores and retrieves document embeddings using ChromaDB.
- **Keyword Search:** Implements BM25 for keyword-based document retrieval.
- **Hybrid Retrieval:** Combines vector search and BM25 keyword search.
- **Cross-Encoder Reranking:** Re-ranks retrieved passages based on query relevance.
- **LLM Integration:** Uses Groq-powered LLM generation for natural-language answers.
- **Source Citations:** Provides supporting document filenames and page references.
- **PDF Upload:** Allows users to upload new PDFs directly through the Streamlit interface and add them to the knowledge base.

## 🏗️ System Architecture

```text
                 PDF Documents
                       |
                       v
                PDF Text Extraction
                    (PyMuPDF)
                       |
                       v
                 Text Cleaning
                       |
                       v
                Text Chunking
                (800 / 150)
                       |
                       v
              Sentence Transformers
                 Embeddings
                       |
                       v
                 ChromaDB
                       |
User Query ---------->|
     |                 |
     v                 v
 Vector Search     BM25 Search
     |                 |
     +--------+--------+
              |
              v
        Hybrid Retrieval
              |
              v
       Cross-Encoder
          Reranking
              |
              v
       Retrieved Context
              |
              v
          Groq LLM
              |
              v
      Grounded Answer
       + Citations
```

## 🛠️ Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| LLM Integration | Groq API |
| LLM Model | OpenAI GPT-OSS 20B via Groq |
| Embeddings | Sentence Transformers |
| Embedding Model | paraphrase-multilingual-MiniLM-L12-v2 |
| Vector Database | ChromaDB |
| Keyword Retrieval | BM25 |
| Retrieval Architecture | Hybrid Search |
| Reranking | Cross-Encoder |
| PDF Processing | PyMuPDF |
| Frontend | Streamlit |
| Environment Management | Python Virtual Environment, python-dotenv |

## 📂 Project Structure

```text
enterprise-rag-assistant/
│
├── app.py
├── requirements.txt
├── .env.example
├── .gitignore
├── README.md
│
├── DATA/
│   ├── pdfs/
│   │   ├── english/
│   │   └── hindi/
│   │
│   └── processed/
│       ├── pages.jsonl
│       ├── chunks.jsonl
│       └── retrieval_benchmark.json
│
├── src/
│   ├── config.py
│   ├── pdf_loader.py
│   ├── text_cleaner.py
│   ├── chunker.py
│   ├── embeddings.py
│   ├── vector_store.py
│   ├── keyword_search.py
│   ├── hybrid_search.py
│   ├── reranker.py
│   ├── generator.py
│   ├── rag_pipeline.py
│   ├── citation_validator.py
│   └── pdf_upload_indexer.py
│
├── scripts/
│   ├── ingest.py
│   ├── process_documents.py
│   ├── index_chunks.py
│   ├── ask.py
│   ├── evaluate.py
│   ├── test_llm.py
│   └── add_pdf_to_index.py
│
├── tests/
│   ├── test_chunker.py
│   ├── test_evaluation.py
│   ├── test_rag.py
│   ├── test_retrieval.py
│   └── test_text_cleaner.py
│
└── vectorstore/
```

## ⚙️ Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/nilay3ghosh/enterprise-rag-assistant.git
```

### 2. Navigate to the Project Directory

```bash
cd enterprise-rag-assistant
```

### 3. Create a Virtual Environment

```bash
python -m venv .venv
```

Activate it on Windows:

```powershell
.venv\Scripts\activate
```

### 4. Install Dependencies

```bash
python -m pip install -r requirements.txt
```

### 5. Configure Environment Variables

Create a `.env` file in the project root using `.env.example` as a template.

Add your Groq API key:

```env
GROQ_API_KEY=your_groq_api_key

GROQ_MODEL=openai/gpt-oss-20b
GROQ_TEMPERATURE=0.1
GROQ_MAX_TOKENS=2048
```

Obtain your API key from the [Groq Console](https://console.groq.com/keys).

**Security:** Never commit your actual `.env` file or API credentials to GitHub.

### 6. Prepare the Knowledge Base

Place your PDF documents in the appropriate directories:

```text
DATA/pdfs/english/
DATA/pdfs/hindi/
```

Ensure that the ChromaDB vectorstore and processed document chunks are initialized using the project's ingestion and indexing scripts.

### 7. Run the Application

```bash
streamlit run app.py
```

Open the local URL provided by Streamlit, usually:

```text
http://localhost:8501
```

## 📄 Adding New PDF Documents

The application supports two ways of adding documents.

### Method 1: Add PDFs Through the Dataset

Place a PDF in the appropriate language directory.

Example:

```text
DATA/pdfs/english/company_policy.pdf
```

Run:

```bash
python -m scripts.add_pdf_to_index --file "DATA/pdfs/english/company_policy.pdf" --language english
```

For Hindi documents:

```bash
python -m scripts.add_pdf_to_index --file "DATA/pdfs/hindi/notice.pdf" --language hindi
```

### Method 2: Upload Directly Through Streamlit

1. Open the Streamlit application.
2. Select a PDF using the sidebar uploader.
3. Choose English or Hindi.
4. Click **Add PDF to Knowledge Base**.
5. Wait for document processing and indexing.
6. Ask questions about the uploaded document.

Newly indexed document chunks are added to the existing retrieval system.

## 🔍 Example Questions

**English:**

- What is the main objective of this document?
- Explain the important guidelines mentioned in the PDF.
- What are the eligibility criteria?
- Summarize the major points of this document.

**Hindi:**

- इस दस्तावेज़ का मुख्य उद्देश्य क्या है?
- पात्रता मानदंड क्या हैं?
- इस दस्तावेज़ में दिए गए मुख्य दिशा-निर्देश समझाइए।

## 🧪 Testing

Run the unit tests:

```bash
python -m unittest discover -s tests -v
```

Test the Groq LLM connection:

```bash
python -m scripts.test_llm
```

Run retrieval evaluation:

```bash
python -m scripts.evaluate
```

## 🔐 Limitations

- The current prototype primarily supports PDFs containing selectable text; scanned image-only PDFs require OCR.
- Answer quality depends on the relevance and quality of retrieved document passages.
- Groq API availability, rate limits and model output limits may affect generation.
- Uploaded PDFs and locally generated ChromaDB data are stored locally; permanent cloud storage is not configured in this prototype.

## 🎯 Project Objective

This project demonstrates practical implementation of Large Language Models (LLMs), Retrieval-Augmented Generation (RAG), multilingual embeddings, vector databases, hybrid information retrieval, reranking, prompt engineering, and interactive AI application development.

---

## 👨‍💻 Author

**Nilay Ghosh**

B.Tech – Computer Science and Engineering

GitHub: [nilay3ghosh](https://github.com/nilay3ghosh)

LinkedIn: [Nilay Ghosh](https://linkedin.com/in/nilay-ghosh)

Email: nilayghosh23@gmail.com
