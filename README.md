# BudgetIQ — Multi-Year Official Union Budget Collection, Chunking, Embeddings & Vector Database

A modular, full-stack prototype for the Budget Intelligence Chatbot. BudgetIQ enables multi-year official Government of India Union Budget collection covering financial years **2017-18 through 2026-27**, safe domain-restricted downloading, page-by-page text extraction via **PyMuPDF**, semantic text chunking (~800 characters with 150-character overlap), persistent semantic search powered by **ChromaDB** and **Sentence Transformers** (`sentence-transformers/all-MiniLM-L6-v2`), two-stage retrieval with **Cross-Encoder Reranking**, and high-performance **Application-Level Response Caching** with Redis and in-memory TTL fallback.

---

## Project Structure

```text
rag/
├── backend/
│   ├── main.py                          # FastAPI app (Chat, Manifest, Extraction, Chunking, Vector DB, AI Evals, Reranking, Caching)
│   ├── schemas.py                       # Pydantic validation schemas (including Caching, Reranking & AI Evaluation schemas)
│   ├── services/
│   │   ├── __init__.py
│   │   ├── chat_service.py              # Phase 8 Cached RAG pipeline: Response Cache -> ChromaDB -> Cross-Encoder -> Groq LLM
│   │   └── vector_service.py            # Phase 5 ChromaDB & SentenceTransformer vector service
│   ├── caching/                         # Phase 8 Response Caching module
│   │   ├── __init__.py                  # Module exports
│   │   ├── config.py                    # CacheConfig (TTL, Redis URL, namespace, prompt/corpus versioning)
│   │   ├── cache_backend.py             # BaseCacheBackend, RedisCacheBackend, and InMemoryTTLCacheBackend
│   │   └── cache_service.py             # ResponseCache singleton, deterministic key generator, metrics tracking
│   ├── reranking/                       # Phase 7 Cross-Encoder reranking module
│   │   ├── __init__.py
│   │   ├── config.py                    # Configurable reranking parameters (model, initial/final K, enable/disable)
│   │   └── reranker.py                  # Singleton CrossEncoderReranker with lazy loading & fallback
│   ├── evaluation/                      # AI Evaluations (AI Evals) module
│   │   ├── __init__.py
│   │   ├── evaluation_dataset.py        # 35+ benchmark test case loader and filtering
│   │   ├── evaluation_metrics.py        # 5 core RAG metrics (Faithfulness, Relevancy, Precision, Recall, Correctness)
│   │   ├── evaluation_runner.py         # Evaluation pipeline runner (bypasses cache for genuine benchmarks)
│   │   └── evaluation_report.py         # Markdown and structured JSON report generator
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
│   │   ├── evaluation_dataset.json      # 35 benchmark test cases across FY 2017-18 to 2026-27
│   │   ├── evaluation_results/          # Persistent evaluation run reports
│   │   ├── document_manifest.json       # Multi-year manifest (FY 2017-18 to 2026-27)
│   │   └── document_registry.json       # Active document registry
│   ├── tests/
│   │   ├── test_backend.py              # 28 backend unit and integration tests
│   │   ├── test_evaluation.py           # 24 AI Evaluation pipeline and metric tests
│   │   ├── test_reranking.py            # 20 Cross-Encoder reranking tests
│   │   ├── test_caching.py              # 21 Response caching unit and integration tests
│   │   └── benchmark_cache_latency.py   # Live cache latency benchmark script
│   ├── requirements.txt                 # fastapi, uvicorn, pydantic, pymupdf, sentence-transformers, chromadb, redis
│   ├── .env.example
│   └── .gitignore
├── src/
│   ├── components/                      # ChatInput, ChatMessage, Sidebar, SourceCard (with CE score), etc.
│   ├── data/                            # Mock documents and suggestions
│   ├── pages/                           # ChatPage, DocumentLibraryPage, EvaluationsPage (with Reranking & Cache status), SettingsPage
│   ├── styles/                          # Layout, component, and evaluation CSS
│   ├── utils/                           # citationUtils.js (grouping with cross-encoder scores), config.js
│   ├── App.jsx                          # React frontend with navigation & page routing
│   └── main.jsx                         # React entry point
├── test_citation_utils.test.js          # Frontend citation and text cleaning test suite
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
- (Optional) Redis server for production caching (in-memory TTL fallback is enabled by default)

### 1. Install Backend Dependencies

```powershell
cd backend
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

> **Note on First Model Load:**  
> The embedding model (`sentence-transformers/all-MiniLM-L6-v2`, ~90 MB) and cross-encoder model (`cross-encoder/ms-marco-MiniLM-L-6-v2`, ~80 MB) require an active internet connection on first run to download weights from Hugging Face Hub. Once downloaded, weights are cached locally at `~/.cache/huggingface/hub/` and reused without network calls.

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

## Phase 8: Application-Level Response Caching

Phase 8 equips BudgetIQ with high-performance **Application-Level Response Caching** to instantly return answers for repeated questions with identical parameters, eliminating ChromaDB retrieval and Groq LLM latency while preserving 100% of source citations.

### Architecture

```
User Question + Financial Year Filter
                  │
                  ▼
         Generate Cache Key
 (SHA-256: query + FY + top_k + reranking + model + versions)
                  │
                  ▼
       Check Cache Backend
      (Redis or In-Memory TTL)
       /                     \
   [CACHE HIT]           [CACHE MISS]
       │                      │
       │                      ▼
       │             ChromaDB Retrieval (Stage 1)
       │                      │
       │                      ▼
       │             Cross-Encoder Reranking (Stage 2)
       │                      │
       │                      ▼
       │             Groq LLM Generation
       │                      │
       │                      ▼
       │             Save to Cache Backend (TTL: 3600s)
       │                      │
       ▼                      ▼
  Return Complete Grounded Response with Sources
```

### Key Features

1. **Redis with In-Memory TTL Fallback**: Uses Redis if `REDIS_URL` is set and reachable; seamlessly falls back to thread-safe in-memory cache if Redis is unavailable or disconnected. Redis is completely optional!
2. **Deterministic Key Generation**:
   - Normalizes question (lowercase, trimmed whitespace, collapsed spaces, trailing punctuation stripped).
   - Isolates by **financial-year filter** (`"2026-27"`, `"2025-26"`, `"all"`). Different financial years never share cached answers.
   - Binds to `top_k`, reranking model and parameters, Groq model name, prompt template version, and corpus version.
3. **Source Metadata Preservation**: Caches the complete RAG response including all retrieved source documents, page numbers, excerpts, similarity scores, and cross-encoder scores.
4. **Safety Filters**:
   - Skips API errors and failed generations.
   - Skips mock responses.
   - Skips insufficient-information / out-of-scope queries (forces live retrieval checks).
5. **Evaluation Isolation**: Benchmark evaluations explicitly bypass response caching (`use_cache=False`), ensuring accuracy and recall metrics measure genuine generation.

### Cache Configuration (`backend/.env`)

| Variable | Default | Description |
|---|---|---|
| `CACHE_ENABLED` | `true` | Enable or disable response caching globally |
| `REDIS_URL` | `""` | Optional Redis URL (e.g. `redis://localhost:6379/0`). If empty, in-memory fallback is used |
| `CACHE_TTL_SECONDS` | `3600` | Expiration time-to-live in seconds (default: 1 hour) |
| `CACHE_MAX_MEMORY_ITEMS` | `1000` | Maximum entries stored in the in-memory fallback cache |

### Cache Monitoring API

#### Check Cache Status & Metrics:
```powershell
Invoke-RestMethod -Uri "http://127.0.0.1:8000/cache/status" -Method Get
```
*Example Response:*
```json
{
  "cache_enabled": true,
  "backend_type": "in-memory",
  "backend_connected": true,
  "hits": 14,
  "misses": 3,
  "total_requests": 17,
  "hit_rate_percentage": 82.35,
  "writes": 3,
  "errors": 0,
  "entry_count": 3,
  "default_ttl_seconds": 3600
}
```

#### Flush Cache:
```powershell
Invoke-RestMethod -Uri "http://127.0.0.1:8000/cache/clear" -Method Post
```

### Response Time Comparison: Cache Miss vs Cache Hit

| Scenario | Cache Status | Actual Latency | Latency Reduction |
|---|---|---|---|
| **First Query** (Cold) | **CACHE MISS** | ~6.89s – 49.27s | Baseline (full RAG) |
| **Repeat Identical Query** | **CACHE HIT** | **6.07 ms** | **99.99% faster** (~8,000x speedup) |
| **Different Financial Year** | **CACHE MISS** | ~6.89s | Segregated key |

---

## Phase 7: Cross-Encoder Reranking

Phase 7 introduces a **two-stage retrieval pipeline** with Cross-Encoder reranking to significantly improve answer quality:

### Architecture

```
User Question
      │
      ▼
Stage 1: ChromaDB Semantic Search
      │  Retrieves top 20 candidate chunks (cosine similarity)
      ▼
Stage 2: Cross-Encoder Reranking
      │  Scores each (question, chunk) pair with ms-marco-MiniLM-L-6-v2
      │  Sorts by relevance score, selects best 6 chunks
      ▼
Groq LLM Generation
      │  Context-grounded answer with source citations
      ▼
Final Answer + Source Cards (with similarity & CE scores)
```

### Configuration

All reranking parameters are configurable via `backend/.env`:

| Variable | Default | Description |
|---|---|---|
| `RERANKING_ENABLED` | `true` | Enable or disable the cross-encoder reranking stage |
| `RERANKING_MODEL` | `cross-encoder/ms-marco-MiniLM-L-6-v2` | Cross-encoder model name |
| `RERANKING_INITIAL_K` | `20` | Candidate chunks retrieved from ChromaDB (Stage 1) |
| `RERANKING_FINAL_K` | `6` | Final chunks passed to the LLM after reranking (Stage 2) |

---

## API Endpoints Reference

| Method | Endpoint | Phase | Description |
|---|---|---|---|
| `POST` | `/chat` | **Phase 8** | Cached RAG chat: Response Cache → ChromaDB → Cross-Encoder → Groq LLM |
| `GET` | `/cache/status` | **Phase 8** | Cache metrics (hits, misses, hit rate, backend type, entries) |
| `POST` | `/cache/clear` | **Phase 8** | Flush response cache across active backends |
| `GET` | `/reranking/status` | **Phase 7** | Cross-Encoder reranking module status and configuration |
| `POST` | `/vector-store/search` | **Phase 5** | Semantic similarity search with optional year/type filters |
| `GET` | `/vector-store/stats` | **Phase 5** | Vector database statistics and metadata breakdowns |
| `POST` | `/vector-store/index` | **Phase 5** | Idempotent chunk indexing into persistent ChromaDB |
| `POST` | `/manifest/batch-chunk` | Phase 4 | Batch text chunking (~800 chars, 150 overlap) |
| `GET` | `/chunks/summary` | Phase 4 | Statistics and document breakdown for all chunks |
| `POST` | `/manifest/batch-extract` | Phase 3 | Batch page-by-page text extraction on downloaded PDFs |
| `POST` | `/manifest/download` | Phase 3 | Domain-validated PDF download into `data/documents/` |
| `GET` | `/manifest` | Phase 3 | Multi-year official document manifest entries |
| `GET` | `/manifest/summary` | Phase 3 | Manifest collection and extraction progress summary |
| `GET` | `/health` | Core | API health check with vector store and cache health |
| `POST` | `/evaluations/run` | **AI Evals** | Run benchmark evaluating Faithfulness, Relevancy, Precision, Recall & Correctness |
| `GET` | `/evaluations/results` | **AI Evals** | List historical AI evaluation runs and metric averages |
| `GET` | `/evaluations/results/{run_id}` | **AI Evals** | Detailed report of a specific evaluation run with failure diagnostics |
| `GET` | `/evaluations/dataset` | **AI Evals** | Curated benchmark dataset of 35+ official Union Budget questions |
| `GET` | `/` | Core | Automatic redirect to Swagger UI (`/docs`) |

---

## Test Suites

All tests run locally via standard Python unittest:

```powershell
cd backend
.\venv\Scripts\python.exe -m unittest discover -s tests -p "test_*.py" -v
```

| Suite | Tests | Status | Description |
|---|---|---|---|
| `test_caching.py` | 21 | **21/21 PASS** | Response cache key generation, TTL, hit/miss, metadata, Redis fallback, API |
| `test_backend.py` | 28 | **28/28 PASS** | Core API, chat, vector store, PDF extraction, health |
| `test_reranking.py` | 20 | **20/20 PASS** | Cross-encoder config, singleton, reranking, metadata preservation |
| `test_evaluation.py` | 24 | **24/24 PASS** | AI evaluation pipeline, 5 RAG metrics, dataset, cache bypass |
| Frontend (`npm test`) | 10 | **10/10 PASS** | Citation grouping, text cleaning, React components |

---

## Troubleshooting & FAQ

### 1. Can BudgetIQ run without Redis?
Yes! BudgetIQ does not require Redis. If `REDIS_URL` is empty or if Redis is unreachable, BudgetIQ automatically activates an in-memory TTL cache with thread-safe locking and capacity eviction.

### 2. Does Response Caching interfere with AI Evaluations?
No. The AI evaluation runner explicitly passes `use_cache=False` so benchmark runs measure genuine retrieval, reranking, and generation without returning cached entries.

### 3. How do I clear the cache?
Send a `POST` request to `http://127.0.0.1:8000/cache/clear` or restart the backend server when using in-memory mode.
