"""FastAPI Backend Application for BudgetIQ.

Supports:
- RAG-based chat using Groq LLM and ChromaDB
- Single PDF registration and extraction
- Multi-year official Union Budget collection manifest (FY 2017-18 to 2026-27)
- Safe PDF downloading with domain validation
- Batch text extraction using PyMuPDF
"""

import os
# Configure native thread pools before importing model libraries.
for _setting in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_setting, "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
from runtime_resources import log_memory
from groq_transport import GroqUnavailable
from services.llm_router import AllProvidersUnavailable, validate_provider_keys_on_startup
from perf_timing import start_perf_request, finish_perf_request, record_stage, log_stage_event, elapsed_ms
from starlette.concurrency import run_in_threadpool

from typing import Optional, List
from pathlib import Path
import secrets
import time
import json
import contextvars
import threading
import asyncio
from collections import deque
from fastapi import FastAPI, HTTPException, Request, status, Query, UploadFile, File, Form, Header
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse

from schemas import (
    ChatRequest,
    ChatResponse,
    HealthResponse,
    RootResponse,
    DocumentListResponse,
    DocumentMetadata,
    ExtractTextRequest,
    ExtractTextResponse,
    ManifestItem,
    ManifestListResponse,
    ManifestSummaryResponse,
    DownloadRequest,
    BatchExtractRequest,
    RetryRequest,
    BatchChunkRequest,
    BatchChunkResponse,
    ChunkSummaryResponse,
    VectorIndexRequest,
    VectorIndexResponse,
    VectorStatsResponse,
    VectorSearchRequest,
    VectorSearchResponse,
    EvaluationRunRequest,
    EvaluationSingleRequest,
    RerankingStatusResponse,
    CacheMetricsResponse,
    CacheClearResponse,
    ImageUploadResponse,
)
from vision import (
    VisionConfig,
    validate_image_bytes,
    format_data_url,
    save_image_to_disk,
    ImageSessionManager,
    VisionService,
)
from services.chat_service import generate_rag_chat_response, generate_mock_chat_response
from services.vector_service import VectorService
from document_processing.document_registry import (
    list_documents,
    get_document_by_id,
    register_document,
    get_documents_dir,
    get_extracted_dir,
)
from document_processing.extract_text import extract_text_from_pdf
from document_processing.manifest_manager import (
    load_manifest,
    get_manifest_entry,
    filter_manifest,
    get_manifest_summary,
)
from document_processing.downloader import (
    download_document,
    download_batch,
    retry_failed_downloads,
)
from document_processing.batch_extract import (
    extract_single,
    extract_batch,
    retry_failed_extractions,
)
from document_processing.chunk_text import (
    chunk_extracted_document,
    chunk_batch,
    get_chunking_summary,
)

app = FastAPI(
    title="BudgetIQ API",
    description=(
        "FastAPI Backend for BudgetIQ — Indian Union Budget Assistant. "
        "Supports multi-year official budget collection (2017-18 to 2026-27), "
        "safe PDF downloading, page-by-page text extraction, text chunking, "
        "persistent semantic search using ChromaDB and Sentence Transformers, "
        "and RAG-based answer generation using Groq LLM."
    ),
    version="0.7.0",
)

# Admit one expensive request before multipart parsing / base64 allocation.
_work_gate = asyncio.Lock()
_active_work_label: Optional[str] = None
_chat_wait_queue: deque[str] = deque()
_MAX_CHAT_QUEUE = max(4, int(os.getenv("MAX_CHAT_QUEUE", "32")))


async def _acquire_work_gate_queued(req_id: str, label: str, timeout_s: float = 60.0) -> bool:
    """Wait in strict FIFO order for _work_gate without busy spinning."""
    global _active_work_label
    if len(_chat_wait_queue) >= _MAX_CHAT_QUEUE:
        return False
    _chat_wait_queue.append(req_id)
    deadline = time.monotonic() + timeout_s
    try:
        while True:
            is_head = _chat_wait_queue and _chat_wait_queue[0] == req_id
            if is_head and not _work_gate.locked():
                try:
                    await asyncio.wait_for(_work_gate.acquire(), timeout=0.05)
                    _active_work_label = label
                    return True
                except asyncio.TimeoutError:
                    pass
            if time.monotonic() >= deadline:
                return False
            await asyncio.sleep(0.05)
    finally:
        try:
            _chat_wait_queue.remove(req_id)
        except ValueError:
            pass


@app.middleware("http")
async def limit_memory_concurrency(request, call_next):
    global _active_work_label
    if request.method == "POST":
        # Bound JSON and multipart bodies, including chunked requests, before parsing.
        max_body = VisionConfig.MAX_IMAGE_SIZE_BYTES + 1024 * 1024
        length = request.headers.get("content-length")
        if length and (not length.isdigit() or int(length) > max_body):
            return JSONResponse(status_code=413, content={"detail": "Request body exceeds upload limit"})
        original_receive = request._receive
        received = 0
        body_complete = False

        async def bounded_receive():
            nonlocal received, body_complete
            if body_complete:
                return await original_receive()
            try:
                message = await asyncio.wait_for(original_receive(), timeout=30)
            except asyncio.TimeoutError:
                raise HTTPException(status_code=408, detail="Request body timeout")
            if message.get("type") == "http.request":
                received += len(message.get("body", b""))
                if received > max_body:
                    raise HTTPException(status_code=413, detail="Request body exceeds upload limit")
                if not message.get("more_body", False):
                    body_complete = True
            else:
                body_complete = True
            return message

        request._receive = bounded_receive
    if request.method != "POST" or request.url.path in ("/cache/clear", "/chat", "/chat/stream"):
        return await call_next(request)
    if _work_gate.locked():
        busy_reason = f" ({_active_work_label} in progress)" if _active_work_label else ""
        return JSONResponse(
            status_code=503,
            headers={"Retry-After": "2"},
            content={"detail": f"Backend is processing another request{busy_reason}. Please retry shortly."},
        )
    async with _work_gate:
        _active_work_label = request.url.path
        try:
            return await call_next(request)
        finally:
            _active_work_label = None

DEFAULT_ORIGINS = [
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "http://localhost:5174",
    "http://127.0.0.1:5174",
]

env_cors = os.getenv("CORS_ORIGINS", os.getenv("ALLOWED_ORIGINS", ""))
if env_cors.strip():
    extra_origins = [o.strip() for o in env_cors.split(",") if o.strip()]
    ALLOWED_ORIGINS = list(dict.fromkeys(DEFAULT_ORIGINS + extra_origins))
else:
    ALLOWED_ORIGINS = DEFAULT_ORIGINS

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


# =========================================================================
# Startup Validation — Safe Persistent Data Checks
# =========================================================================

import logging
logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO").upper())

startup_logger = logging.getLogger("budgetiq.startup")
logger = logging.getLogger("budgetiq.api")


@app.on_event("startup")
async def validate_persistent_storage():
    """Validate critical persistent directories and ChromaDB collection on application boot.

    Logs clear warnings if data is missing rather than silently creating empty databases.
    Native models are loaded only on first use.
    """
    from pathlib import Path as _Path

    data_dir = _Path(__file__).resolve().parent / "data"
    validate_provider_keys_on_startup()
    critical_dirs = {
        "documents": data_dir / "documents",
        "extracted": data_dir / "extracted",
        "chunks": data_dir / "chunks",
        "chroma_db": data_dir / "chroma_db",
    }

    for name, path in critical_dirs.items():
        if path.exists():
            startup_logger.info(f"[OK] {name}/ directory found at {path}")
        else:
            startup_logger.warning(
                f"[WARN] {name}/ directory missing at {path}. "
                "Some features may be unavailable until data is ingested or restored from backup."
            )

    startup_logger.info("ChromaDB, embeddings and reranking are lazy; all features remain enabled.")
    try:
        from local_onnx import resolve_inference_backend, check_onnx_assets
        backend_mode = resolve_inference_backend()
        if backend_mode == "onnx":
            asset_status = check_onnx_assets()
            if asset_status["ready"]:
                startup_logger.info(f"[OK] Validated ONNX FP32 model assets present (variant={asset_status['variant']}).")
            else:
                startup_logger.error(
                    "[ERROR] INFERENCE_BACKEND=onnx selected, but ONNX assets are missing: %s. "
                    "Run 'python prepare_onnx_deployment.py' during build.",
                    asset_status["missing"],
                )
        else:
            startup_logger.info("[INFO] Inference backend configured as 'torch'.")
    except Exception as onnx_chk_err:
        startup_logger.warning(f"[WARN] Could not check inference backend assets at startup: {onnx_chk_err}")
    log_memory("startup")

    # Validate Response Caching backend
    try:
        from caching.cache_service import get_cache_instance
        from caching.config import CacheConfig

        cache = get_cache_instance()
        if CacheConfig.CACHE_ENABLED:
            startup_logger.info(
                f"[OK] Response cache enabled using backend '{cache.active_backend.backend_type}' "
                f"(default TTL: {CacheConfig.get_ttl()}s)."
            )
        else:
            startup_logger.info("[INFO] Response cache is disabled (CACHE_ENABLED=false).")
    except Exception as e:
        startup_logger.error(f"[ERROR] Response cache initialization check failed: {e}")


# =========================================================================
# Core Status & Chat Endpoints
# =========================================================================


from fastapi.responses import RedirectResponse, FileResponse


@app.get(
    "/",
    summary="Root Redirect to API Documentation",
    tags=["General"],
)
async def get_root():
    """Redirect root path to interactive Swagger UI documentation."""
    return RedirectResponse(url="/docs")


@app.get(
    "/health",
    response_model=HealthResponse,
    summary="Health Check",
    tags=["Monitoring"],
)
async def get_health():
    """Return comprehensive health status and vector store monitoring."""
    cache_backend_name = "in-memory"
    cache_status_str = "ready"
    try:
        from caching.cache_service import get_cache_instance
        from caching.config import CacheConfig
        if not CacheConfig.CACHE_ENABLED:
            cache_status_str = "disabled"
        else:
            cache = get_cache_instance()
            cache_backend_name = cache.active_backend.backend_type
            cache_status_str = "ready" if cache.active_backend.is_healthy() else "degraded"
    except Exception:
        cache_status_str = "degraded"

    try:
        vs = VectorService.get_instance()
        if vs._client is None:
            return {
                "status": "healthy", "phase": 6, "vector_store_status": "not_loaded",
                "cache_status": cache_status_str, "cache_backend": cache_backend_name,
                "total_records": None, "documents_indexed": None, "storage_validated": False,
                "warnings": ["Vector store validation deferred until first use."],
            }
        # Report last explicit stats without blocking behind an in-flight model request.
        stats = vs._last_stats or {"status": "loaded", "total_records": None,
                                  "total_documents_indexed": None}
        return {
            "status": "healthy",
            "phase": 6,
            "vector_store_status": stats.get("status", "ready"),
            "cache_status": cache_status_str,
            "cache_backend": cache_backend_name,
            "total_records": stats.get("total_records", 0),
            "documents_indexed": stats.get("total_documents_indexed", 0),
            "storage_validated": stats.get("status") == "ready",
            "warnings": [stats["error"]] if stats.get("error") else [],
        }
    except Exception as e:
        return {
            "status": "healthy",
            "phase": 6,
            "vector_store_status": "degraded",
            "cache_status": cache_status_str,
            "cache_backend": cache_backend_name,
            "total_records": 0,
            "documents_indexed": 0,
            "storage_validated": False,
            "warnings": [str(e)],
        }


@app.post(
    "/chat",
    response_model=ChatResponse,
    summary="Process Budget Question (RAG with Groq LLM or Vision)",
    tags=["Chat"],
)
async def post_chat(payload: ChatRequest):
    """Receive a budget question and generate a factually grounded answer using Groq and ChromaDB or Multimodal Vision."""
    global _active_work_label
    t_endpoint_start = time.perf_counter()
    req_id, _, perf_tokens = start_perf_request()
    log_stage_event("request_received", "endpoint=/chat")
    acquired_gate = False
    try:
        from services.chat_service import try_get_cached_chat_response

        t_val = time.perf_counter()
        query_text = payload.get_query()
        record_stage("request_validation", elapsed_ms(t_val))

        # Fast-path text cache hits without waiting behind _work_gate or heavy locks
        cached_fast = try_get_cached_chat_response(
            question=query_text,
            financial_year=payload.financial_year,
            top_k=payload.top_k or 5,
            conversation_id=payload.conversation_id,
            image_id=payload.image_id,
        )
        if cached_fast is not None:
            if payload.session_token:
                cached_fast["session_token"] = payload.session_token
            record_stage("total", elapsed_ms(t_endpoint_start))
            return JSONResponse(content=cached_fast, headers={"X-Request-Id": req_id})

        t_gate = time.perf_counter()
        acquired_gate = await _acquire_work_gate_queued(req_id, "/chat", timeout_s=60.0)
        if not acquired_gate:
            busy_reason = f" ({_active_work_label} in progress)" if _active_work_label else ""
            return JSONResponse(
                status_code=503,
                headers={"Retry-After": "2", "X-Request-Id": req_id},
                content={"detail": f"Backend queue is full or busy{busy_reason}. Please retry shortly."},
            )
        record_stage("work_gate_wait", elapsed_ms(t_gate))

        response_data = await run_in_threadpool(generate_rag_chat_response,
            question=query_text,
            financial_year=payload.financial_year,
            top_k=payload.top_k or 5,
            conversation_id=payload.conversation_id,
            image_id=payload.image_id,
            session_token=payload.session_token,
        )
        record_stage("total", elapsed_ms(t_endpoint_start))
        return JSONResponse(content=response_data, headers={"X-Request-Id": req_id})
    except (GroqUnavailable, AllProvidersUnavailable) as exc:
        return JSONResponse(status_code=exc.status_code,
                            headers={"Retry-After": str(exc.retry_after), "X-Request-Id": req_id},
                            content={"detail": str(exc)})
    except PermissionError as pe:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=str(pe),
        )
    except ValueError as ve:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(ve),
        )
    except RuntimeError as re:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(re),
        )
    except Exception as e:
        logger.exception(f"Unexpected chat processing error: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="An unexpected error occurred during chat processing. Please try again later.",
        )
    finally:
        if acquired_gate:
            _active_work_label = None
            _work_gate.release()
        finish_perf_request(perf_tokens)


def _format_sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


@app.post(
    "/chat/stream",
    summary="Stream Budget Question Response via SSE",
    tags=["Chat"],
)
async def post_chat_stream(payload: ChatRequest, request: Request):
    """Stream token-by-token RAG or Vision answers via Server-Sent Events after retrieval completes."""
    global _active_work_label
    t_endpoint_start = time.perf_counter()
    req_id, _, perf_tokens = start_perf_request()
    log_stage_event("request_received", "endpoint=/chat/stream")
    acquired_gate = False
    try:
        from services.chat_service import try_get_cached_chat_response, iter_rag_chat_stream

        t_val = time.perf_counter()
        query_text = payload.get_query()
        record_stage("request_validation", elapsed_ms(t_val))

        # Fast-path text cache hit without waiting behind _work_gate
        cached_fast = try_get_cached_chat_response(
            question=query_text,
            financial_year=payload.financial_year,
            top_k=payload.top_k or 5,
            conversation_id=payload.conversation_id,
            image_id=payload.image_id,
        )
        if cached_fast is not None:
            if payload.session_token:
                cached_fast["session_token"] = payload.session_token
            record_stage("total", elapsed_ms(t_endpoint_start))
            finish_perf_request(perf_tokens)

            async def cached_stream():
                yield _format_sse("meta", {
                    "request_id": req_id,
                    "cached": True,
                    "mode": cached_fast.get("mode", "rag"),
                    "model": cached_fast.get("model"),
                })
                if cached_fast.get("answer"):
                    yield _format_sse("token", {"request_id": req_id, "token": cached_fast["answer"]})
                yield _format_sse("done", {"request_id": req_id, **cached_fast})

            return StreamingResponse(
                cached_stream(),
                media_type="text/event-stream",
                headers={
                    "Cache-Control": "no-cache",
                    "Connection": "keep-alive",
                    "X-Accel-Buffering": "no",
                    "X-Request-Id": req_id,
                },
            )

        if len(_chat_wait_queue) >= _MAX_CHAT_QUEUE:
            finish_perf_request(perf_tokens)
            return JSONResponse(
                status_code=503,
                headers={"Retry-After": "2", "X-Request-Id": req_id},
                content={"detail": "Request queue is currently full. Please retry shortly."},
            )

        ctx = contextvars.copy_context()

        async def event_stream():
            nonlocal acquired_gate
            global _active_work_label
            cancel_event = threading.Event()
            status_events: deque[dict] = deque()
            gen = None
            enqueued = False
            try:
                if _work_gate.locked() or _chat_wait_queue:
                    _chat_wait_queue.append(req_id)
                    enqueued = True
                    pos = len(_chat_wait_queue)
                    yield _format_sse("status", {
                        "request_id": req_id,
                        "status": "queued",
                        "position": pos,
                        "detail": f"Queued (#{pos}) — waiting to process...",
                    })
                else:
                    _chat_wait_queue.append(req_id)
                    enqueued = True

                t_gate = time.perf_counter()
                gate_deadline = time.monotonic() + float(os.getenv("CHAT_QUEUE_TIMEOUT_SECONDS", "90"))
                while True:
                    if await request.is_disconnected():
                        cancel_event.set()
                        log_stage_event("client_disconnected", "endpoint=/chat/stream stage=queued")
                        return
                    is_head = _chat_wait_queue and _chat_wait_queue[0] == req_id
                    if is_head and not _work_gate.locked():
                        try:
                            await asyncio.wait_for(_work_gate.acquire(), timeout=0.05)
                            acquired_gate = True
                            _active_work_label = "/chat/stream"
                            break
                        except asyncio.TimeoutError:
                            pass
                    if time.monotonic() >= gate_deadline:
                        yield _format_sse("error", {
                            "request_id": req_id,
                            "detail": "Request timed out while waiting in queue. Please try again.",
                            "status": 503,
                            "retry_after": 2,
                        })
                        return
                    await asyncio.sleep(0.05)

                if enqueued:
                    try:
                        _chat_wait_queue.remove(req_id)
                    except ValueError:
                        pass
                    enqueued = False
                record_stage("work_gate_wait", elapsed_ms(t_gate))

                yield _format_sse("status", {
                    "request_id": req_id,
                    "status": "processing",
                    "detail": "Searching official budget documents...",
                })

                gen = iter_rag_chat_stream(
                    question=query_text,
                    financial_year=payload.financial_year,
                    top_k=payload.top_k or 5,
                    conversation_id=payload.conversation_id,
                    image_id=payload.image_id,
                    session_token=payload.session_token,
                    status_cb=status_events.append,
                    cancel_event=cancel_event,
                )
                _SENTINEL = object()

                def _next_item():
                    return next(gen, _SENTINEL)

                while True:
                    if await request.is_disconnected():
                        cancel_event.set()
                        log_stage_event("client_disconnected", "endpoint=/chat/stream")
                        break
                    item = await run_in_threadpool(ctx.run, _next_item)
                    while status_events:
                        yield _format_sse("status", {"request_id": req_id, **status_events.popleft()})
                    if item is _SENTINEL:
                        break
                    event_name, data = item
                    payload_out = {"request_id": req_id, **data}
                    if event_name == "done":
                        record_stage("total", elapsed_ms(t_endpoint_start))
                    yield _format_sse(event_name, payload_out)
            except (GroqUnavailable, AllProvidersUnavailable) as exc:
                yield _format_sse("error", {
                    "request_id": req_id,
                    "detail": str(exc),
                    "status": exc.status_code,
                    "retry_after": exc.retry_after,
                })
            except PermissionError as pe:
                yield _format_sse("error", {"request_id": req_id, "detail": str(pe), "status": 403})
            except ValueError as ve:
                yield _format_sse("error", {"request_id": req_id, "detail": str(ve), "status": 400})
            except RuntimeError as re_err:
                yield _format_sse("error", {"request_id": req_id, "detail": str(re_err), "status": 503})
            except Exception as exc:
                logger.exception(f"Unexpected streaming chat error: {exc}")
                yield _format_sse("error", {
                    "request_id": req_id,
                    "detail": "An unexpected error occurred during chat streaming. Please try again later.",
                    "status": 500,
                })
            finally:
                cancel_event.set()
                if enqueued:
                    try:
                        _chat_wait_queue.remove(req_id)
                    except ValueError:
                        pass
                if gen is not None:
                    try:
                        await run_in_threadpool(gen.close)
                    except Exception:
                        pass
                if acquired_gate:
                    acquired_gate = False
                    _active_work_label = None
                    _work_gate.release()
                finish_perf_request(perf_tokens)

        return StreamingResponse(
            event_stream(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
                "X-Request-Id": req_id,
            },
        )
    except Exception:
        if acquired_gate:
            _active_work_label = None
            _work_gate.release()
        finish_perf_request(perf_tokens)
        raise


@app.post(
    "/chat/upload-image",
    response_model=ImageUploadResponse,
    summary="Upload Image for Multimodal Understanding",
    tags=["Vision"],
)
async def post_upload_image(
    file: UploadFile = File(..., description="Image file (PNG, JPG, JPEG up to 10MB)"),
    conversation_id: Optional[str] = Form(None, description="Optional conversation session ID"),
    session_token: Optional[str] = Form(None, description="Optional secret session token"),
):
    """Upload an image file, validate magic bytes, extract structured financial tables, and create session context."""
    t_upload_start = time.perf_counter()
    req_id, _, perf_tokens = start_perf_request()
    log_stage_event("request_received", "endpoint=/chat/upload-image")
    try:
        t_read = time.perf_counter()
        try:
            file_bytes = await file.read(VisionConfig.MAX_IMAGE_SIZE_BYTES + 1)
        finally:
            await file.close()
        record_stage("image_read", elapsed_ms(t_read), f"bytes={len(file_bytes)}")

        t_val = time.perf_counter()
        is_valid, error_msg, metadata = validate_image_bytes(
            file_bytes=file_bytes,
            filename=file.filename or "upload.png",
            content_type=file.content_type,
        )
        record_stage("image_validation", elapsed_ms(t_val))

        if not is_valid:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=error_msg,
            )

        # Resolve or create conversation session with token validation
        session_mgr = ImageSessionManager.get_instance()
        try:
            session, verified_token = session_mgr.get_or_create_session(
                conversation_id=conversation_id,
                session_token=session_token,
            )
        except PermissionError as pe:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=str(pe),
            )

        c_id = session["conversation_id"]
        if len(session.get("images", {})) >= 16:
            raise HTTPException(status_code=429, detail="This conversation has reached its 16-image limit")
        image_id = f"img-{int(time.time())}-{secrets.token_hex(4)}"

        # Generate data URL
        t_b64 = time.perf_counter()
        data_url = format_data_url(file_bytes, metadata["mime_type"])
        record_stage("image_base64_encode", elapsed_ms(t_b64))

        # Persist image to upload directory
        t_save = time.perf_counter()
        target_path = save_image_to_disk(file_bytes, image_id, Path(metadata["filename"]).suffix)
        record_stage("image_disk_save", elapsed_ms(t_save))

        del file_bytes

        # Perform deep structured vision extraction
        vision_service = VisionService.get_instance()
        t_vis = time.perf_counter()
        try:
            structured_desc = await run_in_threadpool(vision_service.extract_structured_analysis, data_url)
        except GroqUnavailable as exc:
            return JSONResponse(status_code=exc.status_code,
                                headers={"Retry-After": str(exc.retry_after), "X-Request-Id": req_id},
                                content={"detail": str(exc)})
        except Exception as e:
            logger.error(f"Image vision analysis error: {e}")
            structured_desc = "Image uploaded, but automatic table extraction failed. Ask a question to retry image analysis."
        record_stage("vision_extraction", elapsed_ms(t_vis))

        # Register image in session
        session_mgr.register_image(
            conversation_id=c_id,
            image_id=image_id,
            filename=metadata["filename"],
            mime_type=metadata["mime_type"],
            file_size=metadata["size_bytes"],
            sha256=metadata["sha256"],
            data_url=data_url,
            file_path=str(target_path),
            structured_analysis=structured_desc,
            session_token=verified_token,
        )

        preview_url = f"/chat/image/{image_id}?session_token={verified_token}"
        record_stage("upload_total", elapsed_ms(t_upload_start))

        return JSONResponse(
            content={
                "image_id": image_id,
                "conversation_id": c_id,
                "session_token": verified_token,
                "filename": metadata["filename"],
                "mime_type": metadata["mime_type"],
                "file_size_bytes": metadata["size_bytes"],
                "width": metadata.get("width"),
                "height": metadata.get("height"),
                "structured_description": structured_desc,
                "preview_url": preview_url,
                "created_at": time.time(),
            },
            headers={"X-Request-Id": req_id},
        )
    finally:
        finish_perf_request(perf_tokens)


@app.get(
    "/chat/image/{image_id}",
    summary="Retrieve Uploaded Image",
    tags=["Vision"],
)
async def get_uploaded_image(
    image_id: str,
    session_token: Optional[str] = Query(None, description="Session ownership token"),
    x_session_token: Optional[str] = Header(None, alias="X-Session-Token"),
):
    """Serve uploaded image securely, verifying session ownership."""
    token = session_token or x_session_token
    session_mgr = ImageSessionManager.get_instance()

    # Enforce ownership check
    if not session_mgr.verify_image_ownership(image_id, token):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Access forbidden: Invalid or missing session authorization token for this image.",
        )

    # Find file
    upload_dir = VisionConfig.UPLOAD_DIR
    target_path = None
    for cand in upload_dir.glob(f"{image_id}.*"):
        target_path = cand
        break

    if not target_path or not target_path.exists():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Image with ID '{image_id}' not found.",
        )

    ext = target_path.suffix.lower()
    mime = "image/png" if ext == ".png" else "image/jpeg"

    return FileResponse(
        path=str(target_path),
        media_type=mime,
        filename=target_path.name,
        headers={"Cache-Control": "private, max-age=3600"},
    )


# =========================================================================
# Reranking Status Endpoint
# =========================================================================


@app.get(
    "/reranking/status",
    summary="Cross-Encoder Reranking Status",
    tags=["Reranking"],
)
async def get_reranking_status():
    """Return the current status of the cross-encoder reranking module.

    Reports whether reranking is enabled, model load status, and configuration.
    """
    try:
        from reranking.reranker import get_reranker_instance
        from reranking.config import RerankingConfig

        reranker = get_reranker_instance()
        return reranker.get_status()
    except Exception as e:
        logger.error(f"Error fetching reranking status: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to retrieve reranking status: {str(e)}",
        )


# =========================================================================
# Response Caching Endpoints (Phase 8)
# =========================================================================


@app.get(
    "/cache/status",
    response_model=CacheMetricsResponse,
    summary="Response Cache Metrics & Status",
    tags=["Response Caching"],
)
async def get_cache_status():
    """Return application-level response cache status and runtime metrics.

    Does NOT expose cached answer contents.
    """
    try:
        from caching.cache_service import get_cache_instance
        cache = get_cache_instance()
        return cache.get_metrics()
    except Exception as e:
        logger.error(f"Error fetching cache status: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to retrieve cache status: {str(e)}",
        )


@app.post(
    "/cache/clear",
    response_model=CacheClearResponse,
    summary="Flush Response Cache",
    tags=["Response Caching"],
)
async def post_cache_clear():
    """Clear all cached responses across active backends."""
    try:
        from caching.cache_service import get_cache_instance
        cache = get_cache_instance()
        success = cache.clear()
        return {
            "success": success,
            "message": "Response cache cleared successfully." if success else "Failed to clear response cache.",
        }
    except Exception as e:
        logger.error(f"Error clearing cache: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to clear cache: {str(e)}",
        )


# =========================================================================
# Single Document Endpoints (Preserved from Phase 3)
# =========================================================================


@app.get(
    "/documents",
    response_model=DocumentListResponse,
    summary="List Registered Documents",
    tags=["Document Processing"],
)
async def get_documents():
    """List all registered budget documents and their extraction status."""
    docs = list_documents()
    return {
        "documents": docs,
        "count": len(docs),
    }


@app.get(
    "/documents/{document_id}",
    response_model=DocumentMetadata,
    summary="Get Document Metadata",
    tags=["Document Processing"],
)
async def get_document(document_id: str):
    """Retrieve metadata for a specific registered document by its ID."""
    doc = get_document_by_id(document_id)
    if not doc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Document with ID '{document_id}' not found in registry.",
        )
    return doc


@app.post(
    "/documents/extract",
    response_model=ExtractTextResponse,
    summary="Extract Text From Local PDF",
    tags=["Document Processing"],
)
async def extract_document_text(payload: ExtractTextRequest):
    """Extract text page-by-page from an existing PDF in data/documents/."""
    docs_dir = get_documents_dir().resolve()
    target_path = (docs_dir / payload.filename).resolve()

    try:
        target_path.relative_to(docs_dir)
    except ValueError:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Access forbidden: Path traversal detected outside the documents folder.",
        )

    if not target_path.exists():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"PDF file '{payload.filename}' was not found in data/documents/.",
        )

    doc_id = payload.document_id or target_path.stem.lower().replace("_", "-").replace(" ", "-")
    doc_title = payload.title or target_path.stem.replace("_", " ").title()
    financial_year = payload.financial_year or "2026-27"
    extracted_dir = get_extracted_dir()

    try:
        result = await run_in_threadpool(extract_text_from_pdf,
            file_path=target_path,
            document_id=doc_id,
            financial_year=financial_year,
            title=doc_title,
            output_dir=extracted_dir,
        )

        register_document(
            document_id=doc_id,
            title=doc_title,
            financial_year=financial_year,
            filename=payload.filename,
            source_url=payload.source_url,
            total_pages=result["total_pages"],
            pages_with_text=result["pages_with_text"],
            status="completed",
            extracted_file=result.get("output_file"),
        )

        return {
            "document_id": doc_id,
            "filename": payload.filename,
            "financial_year": financial_year,
            "total_pages": result["total_pages"],
            "pages_with_text": result["pages_with_text"],
            "status": "completed",
            "extracted_file": result.get("output_file"),
            "message": (
                f"Successfully extracted text from '{payload.filename}': "
                f"{result['pages_with_text']}/{result['total_pages']} pages contain text."
            ),
            "error": None,
        }

    except Exception as e:
        register_document(
            document_id=doc_id,
            title=doc_title,
            financial_year=financial_year,
            filename=payload.filename,
            source_url=payload.source_url,
            total_pages=0,
            pages_with_text=0,
            status="failed",
            error_message=str(e),
        )

        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Extraction failed for '{payload.filename}': {str(e)}",
        )


# =========================================================================
# Multi-Year Manifest & Batch Endpoints (2017-18 to 2026-27)
# =========================================================================


@app.get(
    "/manifest",
    response_model=ManifestListResponse,
    summary="List Document Manifest",
    tags=["Manifest & Collection"],
)
async def get_manifest_list(
    financial_year: Optional[str] = Query(None, description="Filter by year (e.g. '2024-25')"),
    doc_type: Optional[str] = Query(None, description="Filter by doc type (e.g. 'budget_speech')"),
    budget_type: Optional[str] = Query(None, description="Filter by 'full' or 'interim'"),
    download_status: Optional[str] = Query(None, description="Filter by 'pending', 'downloaded', 'failed', 'manual_required'"),
    extraction_status: Optional[str] = Query(None, description="Filter by 'pending', 'completed', 'failed'"),
):
    """List official budget documents from the multi-year manifest with optional filtering."""
    items = filter_manifest(
        financial_year=financial_year,
        doc_type=doc_type,
        budget_type=budget_type,
        download_status=download_status,
        extraction_status=extraction_status,
    )
    return {
        "items": items,
        "count": len(items),
    }


@app.get(
    "/manifest/summary",
    response_model=ManifestSummaryResponse,
    summary="Manifest Collection & Extraction Progress",
    tags=["Manifest & Collection"],
)
async def get_manifest_progress():
    """Return overall and per-financial-year download and extraction progress statistics."""
    summary = get_manifest_summary()
    return summary


@app.get(
    "/documents/{document_id}/pdf",
    summary="Serve Original Union Budget PDF",
    tags=["Manifest & Collection"],
)
async def get_document_pdf(document_id: str):
    """Safely stream the original verified official Union Budget PDF for browser viewing.

    Prevents path traversal, validates local presence in data/documents/,
    and returns application/pdf with Content-Disposition: inline.
    """
    if "/" in document_id or "\\" in document_id or ".." in document_id:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Access forbidden: Path traversal detected in document ID.",
        )

    docs_dir = get_documents_dir().resolve()

    # 1. Look up document in manifest
    entry = get_manifest_entry(document_id)
    target_path: Optional[Path] = None

    if entry and entry.get("local_filename"):
        candidate = (docs_dir / entry["local_filename"]).resolve()
        try:
            candidate.relative_to(docs_dir)
            if candidate.exists() and candidate.is_file():
                target_path = candidate
        except ValueError:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Access forbidden: Path traversal detected.",
            )

    # 2. Fallback search by document_id or filename
    if not target_path:
        safe_id = "".join(c for c in document_id if c.isalnum() or c in ("-", "_", ".", " "))
        for candidate_name in (safe_id, f"{safe_id}.pdf", safe_id.replace("-", "_")):
            cand = (docs_dir / candidate_name).resolve()
            try:
                cand.relative_to(docs_dir)
                if cand.exists() and cand.is_file():
                    target_path = cand
                    break
            except ValueError:
                pass

    if not target_path or not target_path.exists():
        doc_title = entry.get("title") if entry else document_id
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Original PDF for '{doc_title}' has not been downloaded or is not present on the server.",
        )

    return FileResponse(
        path=str(target_path),
        media_type="application/pdf",
        filename=target_path.name,
        headers={
            "Content-Disposition": f'inline; filename="{target_path.name}"',
            "Cache-Control": "public, max-age=86400",
        },
    )


@app.post(
    "/manifest/download",
    summary="Download Official Documents",
    tags=["Manifest & Collection"],
)
async def post_download_documents(payload: DownloadRequest):
    """Download verified official Union Budget PDFs from indiabudget.gov.in into data/documents/."""
    try:
        if payload.document_id:
            res = download_document(payload.document_id, force=payload.force)
            return res
        else:
            res = download_batch(
                document_ids=payload.document_ids,
                financial_year=payload.financial_year,
                limit=payload.limit,
                force=payload.force,
            )
            return res
    except ValueError as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(e))


@app.post(
    "/manifest/batch-extract",
    summary="Batch Extract Downloaded Documents",
    tags=["Manifest & Collection"],
)
async def post_batch_extract(payload: BatchExtractRequest):
    """Extract readable text page-by-page across downloaded documents in data/documents/."""
    try:
        res = extract_batch(
            document_ids=payload.document_ids,
            financial_year=payload.financial_year,
            limit=payload.limit,
            force=payload.force,
        )
        return res
    except Exception as e:
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(e))


@app.post(
    "/manifest/retry",
    summary="Retry Failed Downloads or Extractions",
    tags=["Manifest & Collection"],
)
async def post_retry(payload: RetryRequest):
    """Retry any failed downloads or failed text extractions."""
    results: dict = {}
    if payload.action in ("download", "all"):
        results["download_retry"] = retry_failed_downloads()
    if payload.action in ("extraction", "all"):
        results["extraction_retry"] = retry_failed_extractions()
    return results


# =========================================================================
# Phase 4: Text Chunking Endpoints
# =========================================================================


@app.post(
    "/manifest/batch-chunk",
    response_model=BatchChunkResponse,
    summary="Batch Text Chunking",
    tags=["Phase 4: Chunking"],
)
@app.post(
    "/chunks/generate",
    response_model=BatchChunkResponse,
    summary="Generate Document Chunks",
    tags=["Phase 4: Chunking"],
    include_in_schema=False,
)
async def post_batch_chunk(payload: BatchChunkRequest):
    """Chunk verified extracted documents into ~800-character segments with 150-char overlap."""
    try:
        if payload.document_id:
            res = chunk_extracted_document(
                doc_id=payload.document_id,
                chunk_size=payload.chunk_size,
                overlap=payload.chunk_overlap,
                force=payload.force,
            )
            status_str = res.get("status")
            completed = 1 if status_str == "completed" else 0
            skipped = 1 if status_str == "skipped" else 0
            failed = 1 if status_str == "failed" else 0
            return {
                "total_requested": 1,
                "completed": completed,
                "skipped": skipped,
                "failed": failed,
                "total_chunks_created": res.get("total_chunks", 0),
                "chunk_size": payload.chunk_size,
                "chunk_overlap": payload.chunk_overlap,
                "results": [res],
            }
        else:
            res = chunk_batch(
                document_ids=payload.document_ids,
                financial_year=payload.financial_year,
                chunk_size=payload.chunk_size,
                overlap=payload.chunk_overlap,
                limit=payload.limit,
                force=payload.force,
            )
            return res
    except Exception as e:
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(e))


@app.get(
    "/chunks/summary",
    response_model=ChunkSummaryResponse,
    summary="Chunking Statistics & Summary",
    tags=["Phase 4: Chunking"],
)
@app.get(
    "/manifest/chunk-summary",
    response_model=ChunkSummaryResponse,
    summary="Chunk Summary Alias",
    tags=["Phase 4: Chunking"],
    include_in_schema=False,
)
async def get_chunks_summary_endpoint():
    """Return summary statistics of all generated document chunks."""
    try:
        return get_chunking_summary()
    except Exception as e:
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(e))


# =========================================================================
# Phase 5: Embeddings & Vector Database Endpoints
# =========================================================================


@app.post(
    "/vector-store/index",
    response_model=VectorIndexResponse,
    summary="Index Chunks into ChromaDB",
    tags=["Phase 5: Vector Database & Embeddings"],
)
@app.post(
    "/embeddings/index",
    response_model=VectorIndexResponse,
    summary="Index Chunks Alias",
    tags=["Phase 5: Vector Database & Embeddings"],
    include_in_schema=False,
)
async def post_vector_index(payload: VectorIndexRequest):
    """Index verified chunk JSON files into persistent ChromaDB.

    Uses sentence-transformers/all-MiniLM-L6-v2 embeddings.
    Idempotent: updates or skips existing IDs rather than creating duplicates.
    """
    try:
        service = VectorService.get_instance()
        res = await run_in_threadpool(service.index_batch,
            document_id=payload.document_id,
            document_ids=payload.document_ids,
            financial_year=payload.financial_year,
            batch_size=payload.batch_size,
            limit=payload.limit,
            force=payload.force,
        )
        return res
    except RuntimeError as re:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(re))
    except Exception as e:
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(e))


@app.get(
    "/vector-store/stats",
    response_model=VectorStatsResponse,
    summary="Vector Database Statistics",
    tags=["Phase 5: Vector Database & Embeddings"],
)
@app.get(
    "/embeddings/stats",
    response_model=VectorStatsResponse,
    summary="Vector Stats Alias",
    tags=["Phase 5: Vector Database & Embeddings"],
    include_in_schema=False,
)
async def get_vector_stats():
    """Return persistent vector database statistics, stored record counts, and metadata breakdowns."""
    try:
        service = VectorService.get_instance()
        return service.get_stats()
    except Exception as e:
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(e))


@app.post(
    "/vector-store/search",
    response_model=VectorSearchResponse,
    summary="Semantic Similarity Search",
    tags=["Phase 5: Vector Database & Embeddings"],
)
@app.post(
    "/embeddings/search",
    response_model=VectorSearchResponse,
    summary="Similarity Search Alias",
    tags=["Phase 5: Vector Database & Embeddings"],
    include_in_schema=False,
)
async def post_vector_search(payload: VectorSearchRequest):
    """Perform semantic similarity search over stored Union Budget chunks.

    Accepts question, top_k count, and optional financial_year and doc_type filters.
    Returns matched chunk text, distance, similarity score, and source metadata.
    """
    try:
        service = VectorService.get_instance()
        res = await run_in_threadpool(service.similarity_search,
            question=payload.question,
            top_k=payload.top_k,
            financial_year=payload.financial_year,
            doc_type=payload.doc_type,
        )
        return res
    except ValueError as ve:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(ve))
    except RuntimeError as re:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(re))
    except Exception as e:
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(e))


# =========================================================================
# AI Evaluations Endpoints
# =========================================================================



@app.post(
    "/evaluations/run",
    summary="Execute AI Evaluation Run",
    tags=["AI Evaluations"],
)
async def post_run_evaluation(payload: EvaluationRunRequest):
    """Execute an evaluation run measuring Faithfulness, Answer Relevancy, Context Precision, Context Recall, and Answer Correctness.

    Options allow filtering by sample_size, question_types, financial_year, top_k, and pass_threshold.
    Reuses existing BudgetIQ RAG pipeline and ChromaDB collections.
    """
    from isolated_jobs import enabled, run
    from evaluation.evaluation_runner import EvaluationRunner, EvaluationRunOptions
    try:
        if enabled():
            return await run_in_threadpool(
                run,
                "evaluation.evaluation_runner",
                "run_evaluation_job",
                {
                    "payload": {
                        "sample_size": payload.sample_size,
                        "question_types": payload.question_types,
                        "financial_year": payload.financial_year,
                        "test_ids": payload.test_ids,
                        "top_k": payload.top_k,
                        "pass_threshold": payload.pass_threshold,
                        "use_llm_evaluator": payload.use_llm_evaluator,
                        "mock_chat_generation": payload.mock_chat_generation,
                    }
                },
            )
        runner = EvaluationRunner()
        opts = EvaluationRunOptions(
            sample_size=payload.sample_size,
            question_types=payload.question_types,
            financial_year=payload.financial_year,
            test_ids=payload.test_ids,
            top_k=payload.top_k,
            pass_threshold=payload.pass_threshold,
            use_llm_evaluator=payload.use_llm_evaluator,
            mock_chat_generation=payload.mock_chat_generation,
        )
        report = await run_in_threadpool(runner.run_batch, options=opts)
        return report
    except Exception as e:
        logger.error(f"Evaluation run failed: {e}")
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(e))


@app.get(
    "/evaluations/results",
    summary="List Previous Evaluation Runs",
    tags=["AI Evaluations"],
)
async def get_evaluation_results(limit: int = Query(20, ge=1, le=100)):
    """Retrieve historical evaluation run summaries with scores and metrics."""
    from evaluation.evaluation_runner import EvaluationRunner
    try:
        runner = EvaluationRunner()
        runs = runner.list_previous_runs(limit=limit)
        return {"total_runs": len(runs), "runs": runs}
    except Exception as e:
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(e))


@app.get(
    "/evaluations/results/{run_id}",
    summary="Get Specific Evaluation Run Report",
    tags=["AI Evaluations"],
)
async def get_evaluation_run_detail(run_id: str):
    """Retrieve the full detailed report for a specific evaluation run."""
    from evaluation.evaluation_runner import EvaluationRunner
    try:
        runner = EvaluationRunner()
        report = runner.get_run_by_id(run_id)
        if not report:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Evaluation run '{run_id}' not found.",
            )
        return report
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(e))


@app.get(
    "/evaluations/dataset",
    summary="Get Evaluation Dataset Summary and Test Cases",
    tags=["AI Evaluations"],
)
async def get_evaluation_dataset(
    question_type: Optional[str] = Query(None, description="Filter by question type"),
    financial_year: Optional[str] = Query(None, description="Filter by financial year"),
    limit: Optional[int] = Query(None, ge=1, le=100),
):
    """Retrieve the curated benchmark evaluation dataset test cases and metadata."""
    from evaluation.evaluation_dataset import EvaluationDataset
    try:
        dataset = EvaluationDataset()
        types = [question_type] if question_type else None
        cases = dataset.filter(question_types=types, financial_year=financial_year, limit=limit)
        return {
            "summary": dataset.get_summary(),
            "returned_count": len(cases),
            "test_cases": [tc.model_dump() for tc in cases],
        }
    except Exception as e:
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(e))


@app.post(
    "/evaluations/test-single",
    summary="Evaluate Single Test Case",
    tags=["AI Evaluations"],
)
async def post_evaluate_single(payload: EvaluationSingleRequest):
    """Run evaluation for a single benchmark or custom question."""
    from isolated_jobs import enabled, run
    from evaluation.evaluation_runner import EvaluationRunner
    from evaluation.evaluation_dataset import EvaluationTestCase
    try:
        if enabled():
            return await run_in_threadpool(
                run,
                "evaluation.evaluation_runner",
                "run_single_evaluation_job",
                {"payload": payload.model_dump()},
            )
        runner = EvaluationRunner()
        if payload.test_id:
            tc = runner.dataset.get_by_id(payload.test_id)
            if not tc:
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail=f"Test case '{payload.test_id}' not found in dataset.",
                )
        else:
            if not payload.question:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail="Either 'test_id' or 'question' must be provided.",
                )
            tc = EvaluationTestCase(
                id=f"adhoc-{int(time.time())}",
                question=payload.question,
                reference_answer=payload.reference_answer or payload.question,
                reference_contexts=payload.reference_contexts or [],
                financial_year=payload.financial_year,
                question_type="factual",
                is_sufficient=True,
            )

        res = await run_in_threadpool(runner.run_single,
            test_case=tc,
            top_k=payload.top_k,
            mock_chat_generation=payload.mock_chat_generation,
        )
        return res.model_dump()
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Single test evaluation failed: {e}")
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(e))


@app.get(
    "/evaluations/report/{run_id}/markdown",
    summary="Get Evaluation Report as Markdown",
    tags=["AI Evaluations"],
)
async def get_evaluation_report_markdown(run_id: str):
    """Generate and return GitHub Flavored Markdown for an evaluation run."""
    from evaluation.evaluation_runner import EvaluationRunner
    from evaluation.evaluation_report import EvaluationReportGenerator
    try:
        runner = EvaluationRunner()
        report = runner.get_run_by_id(run_id)
        if not report:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Evaluation run '{run_id}' not found.",
            )
        generator = EvaluationReportGenerator()
        md = generator.generate_markdown(report)
        return {"run_id": run_id, "markdown": md}
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(e))


