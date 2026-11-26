# BudgetIQ Render Free (512 MB RAM) Deployment & Memory Report

## Executive Summary

With the Torch-free **ONNX Runtime (`fp32`)** inference path (`requirements-onnx.txt` + `local_onnx.py` + `isolated_jobs.py`), BudgetIQ operates cleanly inside a **512 MiB** Linux container across startup, ChromaDB vector search (`budgetiq_chunks`, 2,636 vectors), Cross-Encoder reranking (`ms-marco-MiniLM-L-6-v2`), response caching, Groq text RAG, multi-turn image vision, isolated native evaluations, isolated PDF extraction, and bounded concurrency — **with all features preserved and zero PyTorch / `sentence-transformers` runtime imports**.

Dynamic `int8` quantization was exported and benchmarked alongside `fp32`, and was **explicitly rejected** by `validate_onnx.py` because it degraded exact top-20 ChromaDB retrieval from 35/35 queries down to 3/35 queries. Validated **FP32 ONNX** achieves `35/35` exact top-20 retrieval match and `35/35` exact top-6 reranked match while keeping container memory under 512 MiB.

---

## Memory Measurements: Before (PyTorch) vs After (ONNX Runtime FP32)

### 1. Isolated Script Profile (`profile_memory.py --full --tests`, Windows 11, Python 3.13, 2,636 vectors)

| Stage | Before (PyTorch) RSS / Peak (MiB) | After (ONNX FP32) RSS / Peak (MiB) | Reduction |
| --- | ---: | ---: | ---: |
| Before app import | 25.95 / 25.95 | 26.45 / 26.45 | Baseline |
| Startup + `/health` | 48.36 / 48.36 | 48.04 / 48.04 | Lazy loading preserved |
| `/vector-store/stats` (no embedding model) | 114.03 / 114.03 | 112.05 / 112.29 | Shared Chroma client |
| Embedding + FY-filtered search | 551.16 / 551.16 | 231.03 / 263.45 | **-58% RSS / -52% Peak** |
| Cross-Encoder rerank (20 candidates) | 655.94 / 661.47 | 238.47 / 274.23 | **-64% RSS / -59% Peak** |
| Native evaluation (reusing model) | 656.09 / 661.47 | 237.96 / 279.45 | **-64% RSS / -58% Peak** |
| Repeated retrieval + reranking | 661.93 / 667.76 | 240.93 / 281.32 | **-64% RSS / -58% Peak** |
| Full backend test suite (`118 tests`) | 695.83 / 722.97 *(109 tests)* | 164.71 / **294.39** *(118 tests)* | **-76% end RSS / -59% Peak** |

### 2. Linux Container (512 MiB Cgroup Limit, `python:3.13-slim`, `requirements-onnx.txt`, Torch-free)

Measured inside a strict 512 MiB Docker container (`Dockerfile.memory`) in both ASGI (`api_bounds2.json` via `profile_api_memory.py`) and live Uvicorn HTTP (`live_peaks.json` via `profile_http_memory.py`):

| Stage | ASGI TestClient RSS / Cgroup Peak (MiB) | Live Uvicorn HTTP RSS / Container Peak (MiB) | Target | Status |
| --- | ---: | ---: | --- | --- |
| Idle (`/health`) | 56.93 / 46.60 | 53.60 / 50.60 | < 150 MB | Pass |
| Chroma stats (`/vector-store/stats`) | 126.31 / 89.74 | — | — | Pass |
| Retrieval only (top-20 search) | 284.26 / 228.08 | — | < 350 MB | Pass |
| Full Text RAG + Reranking (`/chat`) | 358.72* / 299.02 | 290.32 / **249.38** | < 350 / 400 MB | Pass (live HTTP 249 MiB cgroup) |
| Cache Hit (`/chat`) | 180.00 / 299.02 | 177.93 / 249.38 | < 350 MB | Pass |
| Image Upload + Vision Follow-up | 183.29 / 299.02 | 181.93 / 249.38 | < 400 MB | Pass |
| Max 2048x2048 (10 MB) Image + Vision | 256.61 / 299.02 | — | < 400 MB | Pass |
| Isolated Evaluation (`/evaluations/run`) | 219.95 / 339.36 | 181.34 / 308.57 | < 400 MB | Pass |
| Isolated PDF Extract (`/documents/extract`) | 220.20 / 339.36 | 181.96 / 308.57 | < 400 MB | Pass |
| 4-Way Concurrency (1x 200, 3x 503) | 358.72 / 339.36 | — | < 450 MB | Pass |

*\*In `profile_api_memory.py`, `TestClient` + `httpx.MockTransport` + sampling thread share the server process, raising process RSS to 358.72 MiB while Linux cgroup peak stayed at **299.02 MiB**. Under the real Uvicorn HTTP server (`live_peaks.json`), `text_rag` peaked at **290.32 MiB RSS** and **249.38 MiB container peak**.*

Both `torch_imported` and `sentence_transformers_imported` were `false` in the Linux ONNX audit, and all **112 Linux container tests** passed (`backups/linux_audit/backend_tests_onnx.log`).

---

## ONNX Compatibility & Quantization Results (`onnx_compatibility.json`)

Tested across **2,636 existing ChromaDB vectors**, **72 embedding probes**, **35 benchmark queries**, and **663 reranking pairs** against local PyTorch reference outputs:

| Variant | Embedding Max Abs Error | Embedding Min Cosine | Reranking Max Abs Error | Tokenizer Exact | Top-20 Retrieval Match | Top-6 Reranking Match | Accepted |
| --- | ---: | ---: | ---: | --- | ---: | ---: | --- |
| **FP32 ONNX** | `1.80e-7` | `0.99999982` | `1.05e-5` | Both `True` | **35 / 35** | **35 / 35** | **Yes** |
| **INT8 Dynamic** | `0.0349` | `0.98005` | `0.5886` | Both `True` | 3 / 35 | 23 / 35 | **No (blocked)** |

Runtime enforces `onnx_compatibility.json` acceptance and SHA-256 verification before loading any ONNX file. Selecting `ONNX_VARIANT=int8` raises an explicit error rather than silently returning inaccurate retrieval results.

---

## Architecture Optimizations Implemented

1. **Torch-free ONNX Inference (`local_onnx.py`)**:
   - Replaces `torch`, `transformers`, and `sentence-transformers` at runtime with `onnxruntime` + Rust `tokenizers` + `numpy`.
   - Uses identical WordPiece `tokenizer.json`, exact `max_length` (256 for embedding, 512 for cross-encoder), masked mean pooling + L2 normalization, and `posix_fadvise(POSIX_FADV_DONTNEED)` to avoid double-counting model weights in Linux page cache.
   - Keeps **at most one ORT session resident in RAM** (`_active`), disables CPU memory arena/pattern preallocation (`enable_cpu_mem_arena=False`, `enable_mem_pattern=False`), restricts ORT to `ORT_ENABLE_BASIC` (no duplicate packed weight copies), forces single-threaded BLAS/ORT, and releases sessions + calls `gc.collect()` + `malloc_trim(0)` after each POST request.
2. **Bounded Concurrency & Body Limits (`main.py`, `runtime_resources.py`)**:
   - Serializes model inference with `MODEL_LOCK` and gates expensive POST endpoints with an `asyncio.Lock` (`_work_gate`, returning `503 Retry-After: 2` before parsing large multipart uploads when busy).
   - Caps POST bodies at `MAX_IMAGE_SIZE_BYTES + 1 MiB` (even without `Content-Length`) with 30s receive timeout.
3. **Subprocess Isolation for Heavy Jobs (`isolated_jobs.py`)**:
   - Releases resident ONNX session and runs `POST /evaluations/run`, `POST /evaluations/test-single`, and PDF `extract_text_from_pdf` inside short-lived subprocesses so PyMuPDF/evaluation memory returns immediately to the OS on completion.
4. **Session, Cache & ChromaDB Memory Bounds**:
   - `VectorService` uses one lazy `PersistentClient`, never loads embeddings during `/health` or `/vector-store/stats`, and pages metadata in batches of 256.
   - `ResponseCache` (in-memory fallback) and `ImageSessionManager` serialize payloads to compact bounded UTF-8 byte buffers (`8 MiB` cap by default) and store only image file paths on disk rather than duplicate base64 strings in RAM.

---

## Render Free Deployment Configuration

Set the Render Web Service **Root Directory** to `backend` (or `rag/backend` depending on repository root).

### Build Command

```sh
pip install -r requirements-onnx.txt && python prepare_onnx_deployment.py
```

### Start Command

```sh
uvicorn main:app --host 0.0.0.0 --port $PORT --workers 1 --limit-concurrency 8
```

### Health Check Path

`/health`

### Required / Recommended Environment Variables

```dotenv
GROQ_API_KEY=<your-groq-api-key>
GROQ_MODEL=qwen/qwen3.8-27b
GROQ_VISION_MODEL=qwen/qwen3.8-27b
INFERENCE_BACKEND=onnx
ONNX_VARIANT=fp32
RERANKING_ENABLED=true
CACHE_ENABLED=true
EMBEDDING_BATCH_SIZE=1
RERANKING_BATCH_SIZE=2
OMP_NUM_THREADS=1
MKL_NUM_THREADS=1
OPENBLAS_NUM_THREADS=1
TOKENIZERS_PARALLELISM=false
CACHE_MAX_MEMORY_BYTES=8388608
SESSION_MAX_MEMORY_BYTES=8388608
CORS_ORIGINS=https://your-frontend-origin.example.com
```

Do **not** use `--workers > 1` or `--reload` on Render Free. For the Vite frontend (`rag/`), set `VITE_API_BASE_URL` to your Render service's HTTPS URL before running `npm run build`.

---

## Render Free Ephemeral Storage & Safe Data Preservation

Render Free instances use an **ephemeral container filesystem** (no persistent disk). Whenever the service sleeps, restarts, or redeploys, runtime writes to `data/image_uploads/`, `data/evaluation_results/`, or dynamically added PDFs are reset to the git/build image.

To keep BudgetIQ safe without adding any external vector DB or storage service:

1. **Core Corpus in Git/Build Image**: Keep the pre-indexed `backend/data/chroma_db/` (2,636 vectors, `chroma.sqlite3` + HNSW index files), `backend/data/chunks/`, `backend/data/document_manifest.json`, `backend/data/document_registry.json`, `backend/data/evaluation_dataset.json`, and `backend/deployment_models/` (`embedding.zip`, `reranking.zip`) committed in the repository so every Render rebuild/restart boots directly with all 2,636 vectors intact.
2. **Pre-Modification Verified Backups**: Use `python backup_restore.py backup` and `python backup_restore.py verify` locally before/after any corpus changes (pre-ONNX backup archived in `backend/backups/`).
3. **Never Auto-Rebuild in Production**: `validate_persistent_storage()` and `VectorService.get_collection()` open the existing `budgetiq_chunks` collection read/search-only (`get_collection`, never silently re-indexing or overwriting).
4. **Ephemeral Runtime State**: Uploaded chat images (`24h` TTL) and ad-hoc evaluation JSONs live only for the active container lifecycle. If Redis (`REDIS_URL`) is optionally supplied, response cache and session text state survive process restarts while remaining 100% optional (automatic in-memory fallback when absent).
