"""FastAPI Backend Application for BudgetIQ.

Supports:
- RAG-based chat using Groq LLM and ChromaDB
- Single PDF registration and extraction
- Multi-year official Union Budget collection manifest (FY 2017-18 to 2026-27)
- Safe PDF downloading with domain validation
- Batch text extraction using PyMuPDF
"""

from typing import Optional, List
from pathlib import Path
from fastapi import FastAPI, HTTPException, status, Query
from fastapi.middleware.cors import CORSMiddleware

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
    version="0.5.0",
)

import os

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

startup_logger = logging.getLogger("budgetiq.startup")
logger = logging.getLogger("budgetiq.api")


@app.on_event("startup")
async def validate_persistent_storage():
    """Validate critical persistent directories and ChromaDB collection on application boot.

    Logs clear warnings if data is missing rather than silently creating empty databases.
    """
    from pathlib import Path as _Path

    data_dir = _Path(__file__).resolve().parent / "data"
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

    # Validate ChromaDB collection
    try:
        vs = VectorService.get_instance()
        validation = vs.validate_vector_store()
        if validation.get("valid"):
            startup_logger.info(
                f"[OK] ChromaDB collection '{vs.collection_name}' validated with "
                f"{validation.get('total_records', 0)} records."
            )
        else:
            for issue in validation.get("issues", []):
                startup_logger.warning(f"[WARN] {issue}")
    except Exception as e:
        startup_logger.error(f"[ERROR] ChromaDB validation failed during startup: {e}")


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
    try:
        vs = VectorService.get_instance()
        stats = vs.get_stats()
        return {
            "status": "healthy",
            "phase": 6,
            "vector_store_status": stats.get("status", "ready"),
            "total_records": stats.get("total_records", 0),
            "documents_indexed": stats.get("total_documents_indexed", 0),
            "storage_validated": True,
            "warnings": [],
        }
    except Exception as e:
        return {
            "status": "healthy",
            "phase": 6,
            "vector_store_status": "degraded",
            "total_records": 0,
            "documents_indexed": 0,
            "storage_validated": False,
            "warnings": [str(e)],
        }


@app.post(
    "/chat",
    response_model=ChatResponse,
    summary="Process Budget Question (RAG with Groq LLM)",
    tags=["Chat"],
)
async def post_chat(payload: ChatRequest):
    """Receive a budget question and generate a factually grounded answer using Groq and ChromaDB."""
    try:
        query_text = payload.get_query()
        response_data = generate_rag_chat_response(
            question=query_text,
            financial_year=payload.financial_year,
            top_k=payload.top_k or 5,
        )
        return response_data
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
        result = extract_text_from_pdf(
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
        res = service.index_batch(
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
        res = service.similarity_search(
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

