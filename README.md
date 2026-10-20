# BudgetIQ — Multi-Year Official Union Budget Collection, Chunking, Embeddings & Vector Database

A modular, full-stack prototype for the Budget Intelligence Chatbot. BudgetIQ enables multi-year official Government of India Union Budget collection covering financial years **2017-18 through 2026-27**, safe domain-restricted downloading, page-by-page text extraction via **PyMuPDF**, semantic text chunking (~800 characters with 150-character overlap), and persistent semantic search powered by **ChromaDB** and **Sentence Transformers** (`sentence-transformers/all-MiniLM-L6-v2`).

---

## Project Structure

```text
rag/
├── backend/
│   ├── main.py                          # FastAPI app (Chat, Manifest, Extraction, Chunking, Vector DB)
│   ├── schemas.py                       # Pydantic validation schemas (including Phase 5 Vector schemas)
│   ├── services/
│   │   ├── __init__.py
│   │   ├── chat_service.py              # Phase 2 mock chat response service
│   │   └── vector_service.py            # Phase 5 ChromaDB & SentenceTransformer vector service
│   ├── document_processing/
│   │   ├── __init__.py
│   │   ├── extract_text.py              # Page-by-page text extraction using PyMuPDF
│   │   ├── document_registry.py         # JSON document metadata registry
│   │   ├── manifest_manager.py          # Multi-year document collection manifest manager
│   │   ├── downloader.py                # Safe, domain-validated PDF downloader
│   │   ├── batch_extract.py             # Batch text extraction coordinator
│   │   └── chunk_text.py                # Phase 4 text chunking service (~800 chars, 150 overlap)
│   ├── data/
│   │   ├── documents/                   # Downloaded official Union Budget PDFs
│   │   ├── extracted/                   # Structured page-by-page extracted JSON files
│   │   ├── chunks/                      # Phase 4 semantic text chunks JSON files
│   │   ├── chroma_db/                   # Phase 5 persistent ChromaDB vector database storage
│   │   ├── document_manifest.json       # Multi-year manifest (FY 2017-18 to 2026-27)
│   │   └── document_registry.json       # Active document registry
│   ├── requirements.txt                 # fastapi, uvicorn, pydantic, pymupdf, sentence-transformers, chromadb
│   ├── .env.example
│   └── .gitignore
├── src/
│   ├── components/                      # ChatInput, ChatMessage, Sidebar, SourceCard, etc.
│   ├── data/                            # Mock documents and suggestions
│   ├── pages/                           # ChatPage, DocumentLibraryPage, SettingsPage
│   ├── styles/                          # Layout and component CSS
│   ├── App.jsx                          # React frontend with FastAPI chat integration
│   └── main.jsx                         # React entry point
├── .env.example
├── index.html
├── package.json
└── README.md
```

---

## Installation & Setup (Windows)

### Prerequisites
- Python 3.10+ (tested with Python 3.13)
- Node.js 18+ and npm

### 1. Install Backend Dependencies

```powershell
cd backend
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

> **Note on First Model Load:**  
> The embedding model (`sentence-transformers/all-MiniLM-L6-v2`) requires an active internet connection on first run to download model weights (~90 MB) from Hugging Face Hub. Once downloaded, weights are cached locally and reused in-memory without recurring network calls.

---

## Running the Application (Windows)

Running BudgetIQ requires two separate terminal windows.

### Terminal 1: Backend (FastAPI + Uvicorn)

```powershell
cd backend
.\venv\Scripts\Activate.ps1
uvicorn main:app --reload --host 127.0.0.1 --port 8000
```

> **Interactive API Documentation (Swagger UI):**  
> Open [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs) in your browser.

### Terminal 2: Frontend (React + Vite)

```powershell
npm run dev
```

> **Web App:** Open [http://localhost:5173](http://localhost:5173).

---

## Phase 5: Embeddings & Vector Database

Phase 5 equips BudgetIQ with dense vector representations and persistent semantic similarity search:

- **Embedding Model:** `sentence-transformers/all-MiniLM-L6-v2` produces consistent 384-dimensional dense vector embeddings. Loaded once via a thread-safe singleton `VectorService` and reused across indexing and queries.
- **Persistent Vector DB:** **ChromaDB** with persistence on disk under `backend/data/chroma_db/`. Existing collections are preserved across server restarts.
- **Repeatable & Idempotent Indexing:** The unique `chunk_id` serves as the ChromaDB primary record ID. Running indexing again safely skips already-indexed chunks without creating duplicates (`force=true` can be passed to re-index/update).
- **Metadata Preservation:** Each record stores verified lineage metadata (`document_id`, `financial_year`, `doc_type`, `title`, `page_number`, `chunk_index`, `character_count`).
- **Semantic Similarity Search:** Matches query questions against stored passages, returning cosine distance, similarity score ($1 - \text{distance}$), real chunk text, and source attribution.
- **Multi-Year & Document-Type Filtering:** Supports filtering searches by financial year (e.g. `2026-27`) and document type (e.g. `budget_speech`).

---

### Vector Database API Usage & Examples

#### 1. Check Vector Store Statistics
Retrieve the total number of stored records, collection name, embedding model dimension, and breakdowns by financial year and document type:

```powershell
Invoke-RestMethod -Uri "http://127.0.0.1:8000/vector-store/stats" -Method Get
```

*Example Response:*
```json
{
  "status": "ready",
  "collection_name": "budgetiq_chunks",
  "total_records": 2636,
  "embedding_model": "sentence-transformers/all-MiniLM-L6-v2",
  "embedding_dimension": 384,
  "persist_directory": "backend/data/chroma_db",
  "total_documents_indexed": 17,
  "documents_indexed": [
    "bag-2022-23", "bag-2024-25", "bag-2025-26", "bag-2026-27",
    "bs-2017-18", "bs-2018-19", "bs-2019-20", "bs-2020-21",
    "bs-2021-22", "bs-2022-23", "bs-2023-24", "bs-2024-25",
    "bs-2025-26", "bs-2026-27", "key-2024-25", "key-2026-27",
    "rec-2026-27"
  ],
  "by_financial_year": {
    "2017-18": 201,
    "2018-19": 195,
    "2019-20": 214,
    "2020-21": 227,
    "2021-22": 190,
    "2022-23": 189,
    "2023-24": 157,
    "2024-25": 218,
    "2025-26": 234,
    "2026-27": 811
  },
  "by_doc_type": {
    "budget_at_a_glance": 262,
    "budget_speech": 1788,
    "key_to_budget": 75,
    "receipt_budget": 511
  }
}
```

---

#### 2. Index Chunks into Vector Store

##### Index all verified chunk files (idempotent, skips existing):
```powershell
$body = @{ force = $false; batch_size = 100 } | ConvertTo-Json
Invoke-RestMethod -Uri "http://127.0.0.1:8000/vector-store/index" -Method Post -ContentType "application/json" -Body $body
```

##### Index a specific document:
```powershell
$body = @{ document_id = "bs-2026-27"; force = $false } | ConvertTo-Json
Invoke-RestMethod -Uri "http://127.0.0.1:8000/vector-store/index" -Method Post -ContentType "application/json" -Body $body
```

##### Index by financial year:
```powershell
$body = @{ financial_year = "2026-27"; force = $false } | ConvertTo-Json
Invoke-RestMethod -Uri "http://127.0.0.1:8000/vector-store/index" -Method Post -ContentType "application/json" -Body $body
```

---

#### 3. Semantic Similarity Search

##### Search Union Budget 2026-27 with a financial year filter:
```powershell
$body = @{
    question = "What initiatives are proposed for tourism, guides, and hospitality?"
    top_k = 3
    financial_year = "2026-27"
} | ConvertTo-Json

Invoke-RestMethod -Uri "http://127.0.0.1:8000/vector-store/search" -Method Post -ContentType "application/json" -Body $body
```

*Example Response:*
```json
{
  "question": "What initiatives are proposed for tourism, guides, and hospitality?",
  "total_results": 3,
  "financial_year_filter": "2026-27",
  "doc_type_filter": null,
  "results": [
    {
      "chunk_id": "bs-2026-27-c0041",
      "document_id": "bs-2026-27",
      "financial_year": "2026-27",
      "doc_type": "budget_speech",
      "title": "Union Budget Speech 2026-27",
      "page_number": 17,
      "text": "I propose to set up a National Institute of Hospitality by upgrading the existing National Council for Hotel Management and Catering Technology. It will function as a bridge between academia, industry and the Government. 67. I also propose a pilot scheme for upskilling 10,000 guides in 20 iconic tourist sites...",
      "distance": 0.3873,
      "similarity_score": 0.6127
    }
  ]
}
```

##### Search with both financial year and document type filters:
```powershell
$body = @{
    question = "What is the fiscal deficit target and economic growth trajectory?"
    top_k = 5
    financial_year = "2026-27"
    doc_type = "budget_speech"
} | ConvertTo-Json

Invoke-RestMethod -Uri "http://127.0.0.1:8000/vector-store/search" -Method Post -ContentType "application/json" -Body $body
```

---

## Multi-Year Budget Collection Workflow (FY 2017-18 to 2026-27)

### 1. Document Discovery & Manifest
The manifest covers 10 financial years (**2017-18 through 2026-27**) verified against official archive pages at [https://www.indiabudget.gov.in](https://www.indiabudget.gov.in).

It prioritizes key document types:
- **Budget Speech** (`budget_speech`)
- **Budget at a Glance** (`budget_at_a_glance`)
- **Annual Financial Statement** (`annual_financial_statement`)
- **Receipt Budget** (`receipt_budget`)
- **Expenditure Profile / Budget** (`expenditure_profile`)
- **Finance Bill** (`finance_bill`)
- **Key to Budget Documents** (`key_to_budget`)

It explicitly distinguishes **Full Budgets** from **Interim Budgets**:
- `2024-25` (Full, July 2024) vs `2024-25` (Interim, February 2024)
- `2019-20` (Full, July 2019) vs `2019-20` (Interim, February 2019)

### 2. Inspecting the Manifest & Progress
```powershell
Invoke-RestMethod -Uri "http://127.0.0.1:8000/manifest/summary" -Method Get
```

### 3. Downloading Official PDFs Safely
```powershell
$body = @{ document_id = "bs-2025-26" } | ConvertTo-Json
Invoke-RestMethod -Uri "http://127.0.0.1:8000/manifest/download" -Method Post -ContentType "application/json" -Body $body
```

### 4. Running Batch Text Extraction
```powershell
$body = @{ financial_year = "2025-26" } | ConvertTo-Json
Invoke-RestMethod -Uri "http://127.0.0.1:8000/manifest/batch-extract" -Method Post -ContentType "application/json" -Body $body
```

### 5. Running Semantic Text Chunking (Phase 4)
```powershell
$body = @{ financial_year = "2026-27" } | ConvertTo-Json
Invoke-RestMethod -Uri "http://127.0.0.1:8000/manifest/batch-chunk" -Method Post -ContentType "application/json" -Body $body
```

---

## API Endpoints Reference

| Method | Endpoint | Phase | Description |
|---|---|---|---|
| `POST` | `/vector-store/search` | **Phase 5** | Semantic similarity search with optional year/type filters |
| `GET` | `/vector-store/stats` | **Phase 5** | Vector database statistics and metadata breakdowns |
| `POST` | `/vector-store/index` | **Phase 5** | Idempotent chunk indexing into persistent ChromaDB |
| `POST` | `/embeddings/search` | **Phase 5** | Similarity search alias |
| `GET` | `/embeddings/stats` | **Phase 5** | Vector statistics alias |
| `POST` | `/embeddings/index` | **Phase 5** | Vector indexing alias |
| `POST` | `/manifest/batch-chunk` | Phase 4 | Batch text chunking (~800 chars, 150 overlap) |
| `GET` | `/chunks/summary` | Phase 4 | Statistics and document breakdown for all chunks |
| `POST` | `/manifest/batch-extract` | Phase 3 | Batch page-by-page text extraction on downloaded PDFs |
| `POST` | `/manifest/download` | Phase 3 | Domain-validated PDF download into `data/documents/` |
| `GET` | `/manifest` | Phase 3 | Multi-year official document manifest entries |
| `GET` | `/manifest/summary` | Phase 3 | Manifest collection and extraction progress summary |
| `POST` | `/manifest/retry` | Phase 3 | Retry failed downloads or extractions |
| `GET` | `/documents` | Phase 1 | Registered documents list |
| `GET` | `/documents/{document_id}` | Phase 1 | Metadata for an individual document |
| `POST` | `/documents/extract` | Phase 1 | Extract single local PDF |
| `GET` | `/health` | Core | API health check |
| `POST` | `/chat` | **Phase 6** | RAG-based chat with Google Gemini and ChromaDB citation attribution |
| `GET` | `/` | Core | Automatic redirect to Swagger UI (`/docs`) |

---

## Troubleshooting & FAQ

### 1. `HuggingFace Hub / Connection Error` on First Model Load
- **Cause:** `sentence-transformers` requires downloading `all-MiniLM-L6-v2` (~90 MB) on the first invocation.
- **Solution:** Ensure your machine has internet access when initializing the model for the first time. The weights are cached at `~/.cache/huggingface/hub/` and subsequent loads are fully offline.

### 2. Dependency Conflicts between `chromadb` and `sentence-transformers`
- **Cause:** PyPI resolution conflicts when installing latest unpinned versions together on Python 3.13.
- **Solution:** Follow `backend/requirements.txt` which pins `huggingface-hub<2.0.0` ensuring both packages resolve cleanly with Python 3.13 ABI wheels.

### 3. Re-indexing without Duplicates
- **Behavior:** ChromaDB indexing is idempotent. Chunk IDs (`bs-2026-27-c0001`, etc.) are unique keys. When running `POST /vector-store/index` with `force=false`, existing chunks are safely skipped. Setting `force=true` updates existing chunks in place.

### 4. Special Characters in Windows PowerShell
- If querying in PowerShell with Indian Rupee symbol or multi-byte Unicode strings, ensure console encoding is UTF-8:
  ```powershell
  [Console]::OutputEncoding = [System.Text.Encoding]::UTF8
  ```
