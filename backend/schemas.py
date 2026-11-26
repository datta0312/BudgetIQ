"""Pydantic request and response schemas for BudgetIQ API."""

from typing import List, Optional, Dict, Any
from pydantic import BaseModel, Field, field_validator


class ChatRequest(BaseModel):
    """Incoming chat request payload."""

    question: Optional[str] = Field(
        None,
        description="The budget question submitted by the user",
        examples=["What are the major announcements in Budget 2026-27?"],
    )
    message: Optional[str] = Field(
        None,
        description="Alternative field name for user message/question",
        examples=["What are the major announcements in Budget 2026-27?"],
    )
    financial_year: Optional[str] = Field(
        None,
        description="Optional filter by financial year (e.g. '2026-27', '2025-26')",
        examples=["2026-27"],
    )
    top_k: int = Field(
        5,
        ge=1,
        le=20,
        description="Number of chunks to retrieve for context",
    )
    conversation_id: Optional[str] = Field(
        None,
        description="Optional conversation identifier for multi-turn sessions",
    )
    image_id: Optional[str] = Field(
        None,
        description="Specific image ID to query within this conversation",
    )
    image_data: Optional[str] = Field(
        None,
        description="Base64 or data URL for inline image queries",
    )
    session_token: Optional[str] = Field(
        None,
        description="Cryptographic session ownership token for secure access",
    )

    @field_validator("question", "message", mode="before")
    @classmethod
    def validate_and_strip_str(cls, value: Any) -> Optional[str]:
        if value is None:
            return None
        if not isinstance(value, str):
            raise ValueError("Input must be a string.")
        trimmed = value.strip()
        if len(trimmed) > 1000:
            raise ValueError("Input exceeds maximum allowed length of 1000 characters.")
        return trimmed or None

    def get_query(self) -> str:
        """Resolve query from question or message."""
        query = (self.question or self.message or "").strip()
        if not query:
            raise ValueError("Either 'question' or 'message' must be provided and non-empty.")
        return query


class SourceItem(BaseModel):
    """Citing source document card."""

    doc: str
    year: Optional[str] = None
    page: Optional[str] = None
    page_number: Optional[int] = None
    excerpt: Optional[str] = None
    text: Optional[str] = None
    chunk_id: Optional[str] = None
    document_id: Optional[str] = None
    doc_type: Optional[str] = None
    similarity_score: Optional[float] = None
    cross_encoder_score: Optional[float] = None


class RerankingMetrics(BaseModel):
    """Performance metrics from the two-stage retrieval pipeline."""

    reranking_enabled: bool = False
    initial_retrieval_k: int = 0
    chunks_retrieved: int = 0
    retrieval_time_seconds: float = 0.0
    reranking_time_seconds: float = 0.0
    total_time_seconds: float = 0.0
    chunks_selected: int = 0
    model_name: Optional[str] = None
    model_ready: bool = False
    top_scores: List[float] = Field(default_factory=list)
    error: Optional[str] = None


class ChatResponse(BaseModel):
    """Response returned for chat queries."""

    question: str
    answer: str
    sources: List[SourceItem] = Field(default_factory=list)
    mode: str = "rag"  # "rag" or "vision"
    financial_year: Optional[str] = None
    model: Optional[str] = None
    reranking_metrics: Optional[RerankingMetrics] = None
    cached: Optional[bool] = False
    cache_hit: Optional[bool] = False
    response_time_seconds: Optional[float] = None
    conversation_id: Optional[str] = None
    image_id: Optional[str] = None
    has_image_context: Optional[bool] = False
    session_token: Optional[str] = None


class ImageUploadResponse(BaseModel):
    """Result of image upload and structured vision analysis."""

    image_id: str
    conversation_id: str
    session_token: str
    filename: str
    mime_type: str
    file_size_bytes: int
    width: Optional[int] = None
    height: Optional[int] = None
    structured_description: str
    preview_url: str
    created_at: float


class CacheMetricsResponse(BaseModel):
    """Metrics and status for application-level response caching."""

    cache_enabled: bool
    backend_type: str
    backend_connected: bool
    hits: int
    misses: int
    total_requests: int
    hit_rate_percentage: float
    writes: int
    errors: int
    entry_count: int
    default_ttl_seconds: int


class CacheClearResponse(BaseModel):
    """Response for cache flush operation."""

    success: bool
    message: str


class RerankingStatusResponse(BaseModel):
    """Status of the cross-encoder reranking module."""

    reranking_enabled: bool
    model_name: str
    model_loaded: bool
    load_error: Optional[str] = None
    initial_retrieval_k: int
    final_context_k: int


class HealthResponse(BaseModel):
    """Health check response."""

    status: str = "healthy"
    phase: int = 6
    vector_store_status: Optional[str] = "ready"
    cache_status: Optional[str] = "ready"
    cache_backend: Optional[str] = "in-memory"
    total_records: Optional[int] = None
    documents_indexed: Optional[int] = None
    storage_validated: Optional[bool] = True
    warnings: List[str] = Field(default_factory=list)


class RootResponse(BaseModel):
    """Root status response."""

    message: str = "BudgetIQ API is running"
    phase: int = 3


# =========================================================================
# Document Registry & Extraction Schemas
# =========================================================================


class DocumentMetadata(BaseModel):
    """Metadata for an indexed or pending budget document."""

    document_id: str
    title: str
    financial_year: str
    filename: str
    file_path: str
    source_url: Optional[str] = None
    total_pages: int = 0
    pages_with_text: int = 0
    status: str = "pending"  # "pending", "completed", "failed"
    extracted_file: Optional[str] = None
    error_message: Optional[str] = None
    updated_at: Optional[str] = None


class DocumentListResponse(BaseModel):
    """List of registered budget documents."""

    documents: List[DocumentMetadata]
    count: int


class ExtractTextRequest(BaseModel):
    """Request payload to extract text from an existing PDF in data/documents/."""

    filename: str = Field(
        ...,
        description="The filename of the PDF inside data/documents/",
        examples=["Key_to_Budget_Document_2026.pdf"],
    )
    document_id: Optional[str] = Field(
        None,
        description="Optional custom document ID; if omitted, derived from filename",
    )
    title: Optional[str] = Field(
        None,
        description="Optional descriptive title for the document",
    )
    financial_year: Optional[str] = Field(
        "2026-27",
        description="Financial year associated with the document (e.g. '2026-27')",
    )
    source_url: Optional[str] = Field(
        None,
        description="Source URL from where the official document was obtained",
    )

    @field_validator("filename", mode="before")
    @classmethod
    def validate_filename(cls, value: str) -> str:
        if not isinstance(value, str):
            raise ValueError("Filename must be a string.")
        trimmed = value.strip()
        if not trimmed:
            raise ValueError("Filename cannot be empty.")
        if "/" in trimmed or "\\" in trimmed or ".." in trimmed:
            raise ValueError("Filename cannot contain path separators or parent directory references ('..').")
        if not trimmed.lower().endswith(".pdf"):
            raise ValueError("Filename must end with '.pdf'.")
        return trimmed


class ExtractTextResponse(BaseModel):
    """Result of PDF text extraction."""

    document_id: str
    filename: str
    financial_year: str
    total_pages: int
    pages_with_text: int
    status: str
    extracted_file: Optional[str] = None
    message: str
    error: Optional[str] = None


# =========================================================================
# Multi-Year Manifest & Batch Collection Schemas
# =========================================================================


class ManifestItem(BaseModel):
    """Entry in the multi-year Union Budget document manifest."""

    document_id: str
    financial_year: str
    budget_type: str = "full"  # "full" or "interim"
    doc_type: str              # e.g. "budget_speech", "budget_at_a_glance", "key_to_budget"
    title: str
    verified_url: Optional[str] = None
    local_filename: str
    download_status: str = "pending"    # "pending", "downloaded", "failed", "manual_required"
    extraction_status: str = "pending"  # "pending", "completed", "failed"
    chunking_status: Optional[str] = "pending"  # "pending", "completed", "failed"
    file_size_bytes: Optional[int] = None
    total_pages: Optional[int] = None
    pages_with_text: Optional[int] = None
    total_chunks: Optional[int] = None
    extracted_file: Optional[str] = None
    chunked_file: Optional[str] = None
    error_message: Optional[str] = None
    notes: Optional[str] = None
    updated_at: Optional[str] = None


class ManifestListResponse(BaseModel):
    """List response for document manifest entries."""

    items: List[ManifestItem]
    count: int


class ManifestSummaryResponse(BaseModel):
    """Overall and per-year download and extraction progress summary."""

    total_documents: int
    downloads: Dict[str, int]
    extractions: Dict[str, int]
    by_financial_year: Dict[str, Dict[str, int]]


class DownloadRequest(BaseModel):
    """Request to download one or more documents from the manifest."""

    document_id: Optional[str] = Field(
        None,
        description="Specific document ID to download (e.g. 'bs-2025-26')",
    )
    document_ids: Optional[List[str]] = Field(
        None,
        description="List of specific document IDs to download",
    )
    financial_year: Optional[str] = Field(
        None,
        description="Filter to download documents for a specific year (e.g. '2024-25')",
    )
    limit: Optional[int] = Field(
        None,
        description="Optional maximum number of documents to download in this batch",
        ge=1,
        le=50,
    )
    force: bool = Field(
        False,
        description="If True, re-downloads even if the file already exists locally",
    )


class BatchExtractRequest(BaseModel):
    """Request to extract text across multiple downloaded documents."""

    document_ids: Optional[List[str]] = Field(
        None,
        description="List of specific document IDs to extract",
    )
    financial_year: Optional[str] = Field(
        None,
        description="Filter to extract documents for a specific year (e.g. '2025-26')",
    )
    limit: Optional[int] = Field(
        None,
        description="Optional maximum number of documents to extract in this batch",
        ge=1,
        le=50,
    )
    force: bool = Field(
        False,
        description="If True, re-extracts already processed documents",
    )


class RetryRequest(BaseModel):
    """Request to retry failed operations."""

    action: str = Field(
        "all",
        description="Operation to retry: 'download', 'extraction', or 'all'",
        examples=["download", "extraction", "all"],
    )


# =========================================================================
# Phase 4 Text Chunking Schemas
# =========================================================================


class BatchChunkRequest(BaseModel):
    """Request to run text chunking on verified extracted documents."""

    document_id: Optional[str] = Field(
        None,
        description="Specific document ID to chunk (e.g. 'key-2026-27')",
    )
    document_ids: Optional[List[str]] = Field(
        None,
        description="Explicit list of document IDs to chunk",
    )
    financial_year: Optional[str] = Field(
        None,
        description="Filter to chunk documents for a specific year (e.g. '2026-27')",
    )
    chunk_size: int = Field(
        800,
        description="Target character length per chunk (default ~800)",
        ge=100,
        le=4000,
    )
    chunk_overlap: int = Field(
        150,
        description="Overlap in characters between consecutive chunks (default ~150)",
        ge=0,
        le=1000,
    )
    limit: Optional[int] = Field(
        None,
        description="Maximum number of documents to process in this run",
        ge=1,
        le=100,
    )
    force: bool = Field(
        False,
        description="If True, re-chunks documents even if already completed",
    )


class ChunkDocumentResult(BaseModel):
    """Chunking result for an individual document."""

    document_id: str
    status: str  # "completed", "skipped", "failed"
    filename: Optional[str] = None
    financial_year: Optional[str] = None
    doc_type: Optional[str] = None
    total_chunks: int = 0
    chunked_file: Optional[str] = None
    empty_pages_skipped: Optional[int] = None
    duplicates_skipped: Optional[int] = None
    message: Optional[str] = None
    error: Optional[str] = None


class BatchChunkResponse(BaseModel):
    """Summary response for batch chunking execution."""

    total_requested: int
    completed: int
    skipped: int
    failed: int
    total_chunks_created: int
    chunk_size: int
    chunk_overlap: int
    results: List[ChunkDocumentResult]


class ChunkSummaryResponse(BaseModel):
    """Statistics and breakdown for all chunked documents."""

    total_documents_manifest: int
    total_extracted_documents: int
    total_chunked_documents: int
    total_chunks_created: int
    average_chunks_per_document: float
    average_chunk_size_chars: float
    by_financial_year: Dict[str, Any]
    by_doc_type: Dict[str, Any]
    documents: List[Dict[str, Any]]


# =========================================================================
# Phase 5: Embeddings and Vector Database Schemas
# =========================================================================


class VectorIndexRequest(BaseModel):
    """Request payload to index chunked budget documents into ChromaDB."""

    document_id: Optional[str] = Field(
        None,
        description="Single document ID to index (e.g. 'bs-2026-27')",
    )
    document_ids: Optional[List[str]] = Field(
        None,
        description="List of specific document IDs to index",
    )
    financial_year: Optional[str] = Field(
        None,
        description="Filter to index documents for a specific year (e.g. '2026-27')",
    )
    batch_size: int = Field(
        100,
        ge=1,
        le=500,
        description="Batch size for embedding calculation and database insertion",
    )
    limit: Optional[int] = Field(
        None,
        ge=1,
        le=100,
        description="Maximum number of documents to process in this run",
    )
    force: bool = Field(
        False,
        description="If True, re-indexes existing chunks via upsert. If False, skips existing chunks.",
    )


class VectorIndexDocumentResult(BaseModel):
    """Indexing outcome for a single document."""

    document_id: str
    status: str  # "completed", "skipped", "failed"
    chunks_indexed: int = 0
    chunks_skipped: int = 0
    chunks_failed: int = 0
    message: Optional[str] = None
    errors: List[str] = Field(default_factory=list)


class VectorIndexResponse(BaseModel):
    """Summary response for vector database indexing run."""

    total_documents_processed: int
    total_chunks_indexed: int
    total_chunks_skipped: int
    total_chunks_failed: int
    total_records_in_db: int
    document_results: List[VectorIndexDocumentResult]
    message: str


class VectorStatsResponse(BaseModel):
    """Detailed statistics and health information for ChromaDB vector database."""

    status: str  # "ready", "empty", "uninitialized"
    collection_name: str
    total_records: int
    embedding_model: str
    embedding_dimension: int
    persist_directory: str
    total_documents_indexed: int
    documents_indexed: List[str]
    by_financial_year: Dict[str, int]
    by_doc_type: Dict[str, int]
    error: Optional[str] = None


class VectorSearchRequest(BaseModel):
    """Request payload for similarity search over vector store."""

    question: str = Field(
        ...,
        description="Query text or question to find relevant budget chunks for",
        examples=["What are the priority areas in Budget 2026-27?"],
    )
    top_k: int = Field(
        5,
        ge=1,
        le=50,
        description="Number of most similar chunk passages to retrieve",
    )
    financial_year: Optional[str] = Field(
        None,
        description="Optional filter by financial year (e.g. '2026-27')",
        examples=["2026-27"],
    )
    doc_type: Optional[str] = Field(
        None,
        description="Optional filter by document type (e.g. 'budget_speech', 'key_to_budget')",
    )

    @field_validator("question", mode="before")
    @classmethod
    def validate_search_question(cls, value: str) -> str:
        if not isinstance(value, str):
            raise ValueError("Search question must be a string.")
        trimmed = value.strip()
        if not trimmed:
            raise ValueError("Search question cannot be empty or contain only whitespace.")
        if len(trimmed) > 1000:
            raise ValueError("Search question exceeds maximum allowed length of 1000 characters.")
        return trimmed

    @field_validator("financial_year", "doc_type", mode="before")
    @classmethod
    def sanitize_search_filters(cls, value: Any) -> Optional[str]:
        if value is None:
            return None
        if not isinstance(value, str):
            return None
        trimmed = value.strip()
        if not trimmed or trimmed.lower() in ("string", "all years", "all", "none", "null", "undefined"):
            return None
        return trimmed


class VectorSearchResultItem(BaseModel):
    """Single matching chunk passage returned from similarity search."""

    chunk_id: str
    document_id: str
    financial_year: Optional[str] = None
    doc_type: Optional[str] = None
    title: Optional[str] = None
    page_number: Optional[int] = None
    text: str
    distance: Optional[float] = None
    similarity_score: Optional[float] = None



class VectorSearchResponse(BaseModel):
    """Response payload for similarity search containing ranked results."""

    question: str
    total_results: int
    results: List[VectorSearchResultItem]
    financial_year_filter: Optional[str] = None
    doc_type_filter: Optional[str] = None
    message: Optional[str] = None


# =========================================================================
# AI Evaluations Schemas
# =========================================================================


class EvaluationRunRequest(BaseModel):
    """Request payload for initiating an AI evaluation run."""

    sample_size: Optional[int] = Field(
        None,
        ge=1,
        le=100,
        description="Limit the number of benchmark test cases to evaluate (e.g. 5 for a quick check)",
        examples=[5],
    )
    question_types: Optional[List[str]] = Field(
        None,
        description="Optional filter by question type: 'factual', 'expenditure', 'comparison', 'insufficient_information'",
        examples=[["factual", "expenditure"]],
    )
    financial_year: Optional[str] = Field(
        None,
        description="Filter test cases by specific financial year (e.g. '2026-27')",
        examples=["2026-27"],
    )
    test_ids: Optional[List[str]] = Field(
        None,
        description="Specific test case IDs to run, e.g. ['eval-001', 'eval-002']",
    )
    top_k: int = Field(
        5,
        ge=1,
        le=10,
        description="Number of context chunks to retrieve for each question",
    )
    pass_threshold: float = Field(
        0.65,
        ge=0.0,
        le=1.0,
        description="Minimum average score required to mark a test case as passed",
    )
    use_llm_evaluator: bool = Field(
        False,
        description="Whether to use Groq LLM for claim-level verification",
    )
    mock_chat_generation: bool = Field(
        False,
        description="Whether to use fast mock responses (avoids consuming Groq API quota)",
    )


class EvaluationSingleRequest(BaseModel):
    """Request payload for evaluating a single question."""

    test_id: Optional[str] = Field(
        None,
        description="Existing test case ID from dataset to run (e.g. 'eval-001')",
    )
    question: Optional[str] = Field(
        None,
        description="Custom question if evaluating ad-hoc query",
    )
    reference_answer: Optional[str] = Field(
        None,
        description="Ground truth reference answer for custom query",
    )
    reference_contexts: Optional[List[str]] = Field(
        None,
        description="Ground truth context excerpts for custom query",
    )
    financial_year: Optional[str] = Field(
        None,
        description="Financial year for filtering retrieval",
    )
    top_k: int = Field(5, ge=1, le=10)
    mock_chat_generation: bool = Field(False)


