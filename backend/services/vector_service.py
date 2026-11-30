"""Vector Database and Embedding Service for BudgetIQ Phase 5.

Provides:
- Persistent vector database management via ChromaDB in backend/data/chroma_db/
- Embedding generation using sentence-transformers/all-MiniLM-L6-v2 (384-dimensional)
- Reusable singleton VectorService with shared embedding function
- Idempotent chunk indexing from verified backend/data/chunks/ JSON files
- Similarity search with top-k ranking and metadata filtering (financial year, doc type)
"""

import json
import logging
import os
import threading
import time
from runtime_resources import serialized_model_work, log_memory
from perf_timing import record_stage, elapsed_ms
from pathlib import Path
from typing import Dict, Any, List, Optional

logger = logging.getLogger("budgetiq.vector_service")

BACKEND_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BACKEND_DIR / "data"
CHUNKS_DIR = DATA_DIR / "chunks"
CHROMA_DB_DIR = Path(os.getenv("CHROMA_DB_DIR", str(DATA_DIR / "chroma_db")))

DEFAULT_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_COLLECTION_NAME = "budgetiq_chunks"
EMBEDDING_DIMENSION = 384


def sanitize_filter_value(val: Optional[str]) -> Optional[str]:
    """Sanitize filter strings to prevent placeholder or empty values from filtering.

    Ignores placeholders like 'string' (Swagger UI default), 'all years', 'all', 'none', ''.
    """
    if not val or not isinstance(val, str):
        return None
    trimmed = val.strip()
    if not trimmed:
        return None
    lower = trimmed.lower()
    if lower in ("string", "all years", "all", "none", "null", "undefined"):
        return None
    return trimmed


class VectorService:
    """Singleton service managing ChromaDB and the Sentence Transformer embedding model."""

    _instance: Optional["VectorService"] = None
    _instance_lock = threading.Lock()

    def __init__(
        self,
        persist_dir: Path = CHROMA_DB_DIR,
        model_name: str = DEFAULT_MODEL_NAME,
        collection_name: str = DEFAULT_COLLECTION_NAME,
    ):
        self.persist_dir = persist_dir
        self.model_name = model_name
        self.collection_name = collection_name
        self._client = None
        self._embedding_function = None
        self._collection = None
        self._last_stats = None
        self._cached_count_for = None

    @classmethod
    def get_instance(cls) -> "VectorService":
        """Return singleton instance of VectorService."""
        if cls._instance is None:
            with cls._instance_lock:
                if cls._instance is None:
                    cls._instance = cls()
        return cls._instance

    @serialized_model_work
    def get_embedding_function(self):
        """Load and cache the validated embedding function (ONNX Runtime in production).

        Never downloads Hugging Face or PyTorch models at runtime unless
        INFERENCE_BACKEND=torch and ALLOW_HF_RUNTIME_DOWNLOAD=true are both set explicitly.
        """
        if self._embedding_function is None:
            from local_onnx import (
                is_onnx_backend,
                verify_onnx_model_ready,
                allow_hf_runtime_download,
                Embeddings,
            )
            if is_onnx_backend():
                if self.model_name != DEFAULT_MODEL_NAME:
                    raise RuntimeError("ONNX artifacts are validated only for the existing MiniLM model")
                verify_onnx_model_ready("embedding")
                self._embedding_function = Embeddings()
                return self._embedding_function
            log_memory("before_embedding_import")
            try:
                backend_dir = Path(__file__).resolve().parent.parent
                local_model_path = backend_dir / "models" / self.model_name
                has_local_weights = (local_model_path / "config.json").exists() and (
                    (local_model_path / "model.safetensors").exists() or (local_model_path / "pytorch_model.bin").exists()
                )
                if not has_local_weights and not allow_hf_runtime_download():
                    raise RuntimeError(
                        f"Runtime Hugging Face download blocked (ALLOW_HF_RUNTIME_DOWNLOAD=false) and local weights "
                        f"were not found at '{local_model_path}'. In production on Render Free (512 MB), use "
                        "INFERENCE_BACKEND=onnx and run 'python prepare_onnx_deployment.py' during build."
                    )

                from chromadb.utils import embedding_functions

                class BoundedEmbeddingFunction(embedding_functions.SentenceTransformerEmbeddingFunction):
                    @serialized_model_work
                    def __call__(self, input):
                        batch_size = max(1, int(os.getenv("EMBEDDING_BATCH_SIZE", "8")))
                        result = []
                        for offset in range(0, len(input), batch_size):
                            result.extend(super().__call__(input[offset:offset + batch_size]))
                        return result

                if has_local_weights:
                    logger.info(f"Loading SentenceTransformer embedding function from local directory: {local_model_path}")
                    self._embedding_function = BoundedEmbeddingFunction(
                        model_name=str(local_model_path)
                    )
                else:
                    logger.info(f"Local embedding model not found at {local_model_path}. Retrieving from online Hugging Face Hub...")
                    self._embedding_function = BoundedEmbeddingFunction(
                        model_name=self.model_name, device="cpu"
                    )
                logger.info("SentenceTransformer embedding function loaded successfully.")
                log_memory("embedding_loaded")
            except MemoryError:
                raise
            except RuntimeError:
                raise
            except ImportError as ie:
                err_msg = (
                    f"Missing required packages for embedding service: {ie}. "
                    "Ensure 'sentence-transformers', 'chromadb', and 'torch' are installed, or set INFERENCE_BACKEND=onnx."
                )
                logger.error(err_msg)
                raise RuntimeError(err_msg) from ie
            except Exception as e:
                err_msg = (
                    f"Failed to load embedding model '{self.model_name}': {str(e)}."
                )
                logger.error(err_msg)
                raise RuntimeError(err_msg) from e

        return self._embedding_function

    @serialized_model_work
    def release_resources(self) -> None:
        """Drop cached ChromaDB client/collection references to free native memory before isolated subprocesses."""
        self._collection = None
        self._embedding_function = None
        self._client = None
        self._cached_count_for = None
        import gc
        gc.collect()
        if os.name == "posix":
            import ctypes
            try:
                ctypes.CDLL(None).malloc_trim(0)
            except AttributeError:
                pass

    @serialized_model_work
    def get_client(self):
        """Return persistent ChromaDB client."""
        if self._client is None:
            t0 = time.perf_counter()
            try:
                import chromadb
                from chromadb.config import Settings

                self.persist_dir.mkdir(parents=True, exist_ok=True)
                self._client = chromadb.PersistentClient(
                    path=str(self.persist_dir),
                    settings=Settings(anonymized_telemetry=False),
                )
                record_stage("chromadb_client_load", elapsed_ms(t0))
            except Exception as e:
                raise RuntimeError(f"Failed to initialize ChromaDB PersistentClient: {str(e)}") from e
        return self._client

    @serialized_model_work
    def get_collection(self):
        """Return the persistent ChromaDB collection with embedding function attached."""
        if self._collection is None:
            t0 = time.perf_counter()
            client = self.get_client()
            ef = self.get_embedding_function()
            self._collection = client.get_collection(
                name=self.collection_name,
                embedding_function=ef,
            )
            record_stage("chromadb_collection_load", elapsed_ms(t0))
        return self._collection

    def validate_vector_store(self) -> Dict[str, Any]:
        """Validate that persistent ChromaDB and collection exist and are populated.

        Prevents silently creating or operating on an empty collection without operator notification.
        """
        issues: List[str] = []
        if not self.persist_dir.exists():
            issues.append(f"ChromaDB persist directory not found at '{self.persist_dir}'.")
            return {
                "status": "missing_directory",
                "valid": False,
                "issues": issues,
                "total_records": 0,
            }

        client = self.get_client()
        existing_collections = [c.name for c in client.list_collections()]
        if self.collection_name not in existing_collections:
            issues.append(
                f"Collection '{self.collection_name}' does not exist in ChromaDB at '{self.persist_dir}'. "
                "The application will not silently create an empty database without indexing."
            )
            return {
                "status": "missing_collection",
                "valid": False,
                "issues": issues,
                "total_records": 0,
            }

        collection = client.get_collection(name=self.collection_name, embedding_function=None)
        count = collection.count()
        if count == 0:
            issues.append(
                f"Collection '{self.collection_name}' exists but contains 0 records. "
                "Indexed budget chunks must be restored or generated."
            )
            return {
                "status": "empty_collection",
                "valid": False,
                "issues": issues,
                "total_records": 0,
            }

        return {
            "status": "ready",
            "valid": True,
            "issues": [],
            "total_records": count,
        }

    def get_stats(self) -> Dict[str, Any]:
        """Return summary statistics of the vector database."""
        try:
            collection = self.get_client().get_collection(name=self.collection_name, embedding_function=None)
            total_records = collection.count()

            # Retrieve metadata summary without document text to conserve memory
            indexed_docs = set()
            by_year: Dict[str, int] = {}
            by_type: Dict[str, int] = {}

            for offset in range(0, total_records, 256):
                all_data = collection.get(include=["metadatas"], limit=256, offset=offset)
                metadatas = all_data.get("metadatas", [])
                for meta in metadatas:
                    if not isinstance(meta, dict):
                        continue
                    doc_id = meta.get("document_id")
                    if doc_id:
                        indexed_docs.add(doc_id)
                    fy = meta.get("financial_year", "Unknown")
                    by_year[fy] = by_year.get(fy, 0) + 1
                    dtype = meta.get("doc_type", "Unknown")
                    by_type[dtype] = by_type.get(dtype, 0) + 1

            self._last_stats = {
                "status": "ready" if total_records > 0 else "empty",
                "collection_name": self.collection_name,
                "total_records": total_records,
                "embedding_model": self.model_name,
                "embedding_dimension": EMBEDDING_DIMENSION,
                "persist_directory": "backend/data/chroma_db",
                "total_documents_indexed": len(indexed_docs),
                "documents_indexed": sorted(list(indexed_docs)),
                "by_financial_year": by_year,
                "by_doc_type": by_type,
            }
            return dict(self._last_stats)
        except Exception as e:
            logger.error(f"Error fetching vector store stats: {e}")
            return {
                "status": "uninitialized",
                "collection_name": self.collection_name,
                "total_records": 0,
                "embedding_model": self.model_name,
                "embedding_dimension": EMBEDDING_DIMENSION,
                "persist_directory": "backend/data/chroma_db",
                "total_documents_indexed": 0,
                "documents_indexed": [],
                "by_financial_year": {},
                "by_doc_type": {},
                "error": str(e),
            }

    @serialized_model_work
    def index_document_chunks(
        self,
        doc_id: str,
        force: bool = False,
        batch_size: int = 100,
    ) -> Dict[str, Any]:
        """Index chunks for a single document from backend/data/chunks/{doc_id}.json.

        Idempotent:
        - If force=False, chunks whose chunk_id already exists in ChromaDB are skipped.
        - If force=True, existing chunk IDs are updated via upsert.
        - Invalid chunks (missing ID, empty text) are safely handled and skipped.
        """
        chunk_file = CHUNKS_DIR / f"{doc_id}.json"
        if not chunk_file.exists() or not chunk_file.is_file():
            err_msg = f"Chunk file for document '{doc_id}' not found at {chunk_file.name}."
            return {
                "document_id": doc_id,
                "status": "failed",
                "chunks_indexed": 0,
                "chunks_skipped": 0,
                "chunks_failed": 0,
                "message": err_msg,
                "errors": [err_msg],
            }

        try:
            with open(chunk_file, "r", encoding="utf-8") as f:
                data = json.load(f)
        except json.JSONDecodeError as jde:
            err_msg = f"Invalid JSON in chunk file '{chunk_file.name}': {str(jde)}"
            return {
                "document_id": doc_id,
                "status": "failed",
                "chunks_indexed": 0,
                "chunks_skipped": 0,
                "chunks_failed": 0,
                "message": err_msg,
                "errors": [err_msg],
            }
        except Exception as e:
            err_msg = f"Failed to read '{chunk_file.name}': {str(e)}"
            return {
                "document_id": doc_id,
                "status": "failed",
                "chunks_indexed": 0,
                "chunks_skipped": 0,
                "chunks_failed": 0,
                "message": err_msg,
                "errors": [err_msg],
            }

        # Resolve top-level metadata defaults
        if isinstance(data, dict):
            raw_chunks = data.get("chunks", [])
            default_doc_id = data.get("document_id") or doc_id
            default_fy = data.get("financial_year") or "Unknown"
            default_dtype = data.get("doc_type") or "budget_document"
            default_title = data.get("title") or default_doc_id
        elif isinstance(data, list):
            raw_chunks = data
            default_doc_id = doc_id
            default_fy = "Unknown"
            default_dtype = "budget_document"
            default_title = default_doc_id
        else:
            err_msg = f"Unexpected data format in '{chunk_file.name}': expected dict or list."
            return {
                "document_id": doc_id,
                "status": "failed",
                "chunks_indexed": 0,
                "chunks_skipped": 0,
                "chunks_failed": 0,
                "message": err_msg,
                "errors": [err_msg],
            }

        if not raw_chunks:
            return {
                "document_id": doc_id,
                "status": "skipped",
                "chunks_indexed": 0,
                "chunks_skipped": 0,
                "chunks_failed": 0,
                "message": f"Document '{doc_id}' has 0 chunks in file.",
                "errors": [],
            }

        collection = self.get_collection()

        valid_records: List[Dict[str, Any]] = []
        chunks_failed = 0
        chunks_skipped = 0
        errors: List[str] = []
        seen_ids = set()

        # Validate and sanitize individual chunk records
        for idx, chunk in enumerate(raw_chunks):
            if not isinstance(chunk, dict):
                chunks_failed += 1
                errors.append(f"Chunk at index {idx} is not a valid JSON object.")
                continue

            chunk_id = chunk.get("chunk_id")
            if not chunk_id or not isinstance(chunk_id, str) or not chunk_id.strip():
                chunks_failed += 1
                errors.append(f"Chunk at index {idx} has missing or empty 'chunk_id'.")
                continue
            chunk_id = chunk_id.strip()

            if chunk_id in seen_ids:
                chunks_skipped += 1
                continue
            seen_ids.add(chunk_id)

            raw_text = chunk.get("text")
            if not raw_text or not isinstance(raw_text, str) or not raw_text.strip():
                chunks_skipped += 1  # Empty or metadata-only record
                continue
            clean_text = raw_text.strip()

            # Sanitize metadata: ChromaDB requires scalar values (str, int, float, bool)
            meta: Dict[str, Any] = {
                "document_id": str(chunk.get("document_id") or default_doc_id),
                "financial_year": str(chunk.get("financial_year") or default_fy),
                "doc_type": str(chunk.get("doc_type") or default_dtype),
                "title": str(chunk.get("title") or default_title),
            }

            page_num = chunk.get("page_number")
            if page_num is not None:
                try:
                    meta["page_number"] = int(page_num)
                except (ValueError, TypeError):
                    pass

            chunk_idx = chunk.get("chunk_index")
            if chunk_idx is not None:
                try:
                    meta["chunk_index"] = int(chunk_idx)
                except (ValueError, TypeError):
                    pass

            char_count = chunk.get("character_count")
            if char_count is not None:
                try:
                    meta["character_count"] = int(char_count)
                except (ValueError, TypeError):
                    meta["character_count"] = len(clean_text)
            else:
                meta["character_count"] = len(clean_text)

            valid_records.append({
                "id": chunk_id,
                "document": clean_text,
                "metadata": meta,
            })

        if not valid_records:
            return {
                "document_id": doc_id,
                "status": "completed" if chunks_skipped > 0 else "failed",
                "chunks_indexed": 0,
                "chunks_skipped": chunks_skipped,
                "chunks_failed": chunks_failed,
                "message": f"No valid chunks to index for '{doc_id}'.",
                "errors": errors,
            }

        # Process in batches to avoid high memory pressure
        chunks_indexed = 0
        total_valid = len(valid_records)

        for i in range(0, total_valid, batch_size):
            batch = valid_records[i : i + batch_size]
            batch_ids = [r["id"] for r in batch]
            batch_docs = [r["document"] for r in batch]
            batch_metas = [r["metadata"] for r in batch]

            if not force:
                # Check for existing records to skip re-embedding
                existing_res = collection.get(ids=batch_ids)
                existing_ids = set(existing_res.get("ids", []))

                to_insert_ids = []
                to_insert_docs = []
                to_insert_metas = []

                for r in batch:
                    if r["id"] in existing_ids:
                        chunks_skipped += 1
                    else:
                        to_insert_ids.append(r["id"])
                        to_insert_docs.append(r["document"])
                        to_insert_metas.append(r["metadata"])

                if to_insert_ids:
                    collection.upsert(
                        ids=to_insert_ids,
                        documents=to_insert_docs,
                        metadatas=to_insert_metas,
                    )
                    chunks_indexed += len(to_insert_ids)
            else:
                collection.upsert(
                    ids=batch_ids,
                    documents=batch_docs,
                    metadatas=batch_metas,
                )
                chunks_indexed += len(batch_ids)

        return {
            "document_id": doc_id,
            "status": "completed",
            "chunks_indexed": chunks_indexed,
            "chunks_skipped": chunks_skipped,
            "chunks_failed": chunks_failed,
            "message": (
                f"Document '{doc_id}': indexed {chunks_indexed} chunks, "
                f"skipped {chunks_skipped}, failed {chunks_failed}."
            ),
            "errors": errors,
        }

    def index_batch(
        self,
        document_id: Optional[str] = None,
        document_ids: Optional[List[str]] = None,
        financial_year: Optional[str] = None,
        batch_size: int = 100,
        limit: Optional[int] = None,
        force: bool = False,
    ) -> Dict[str, Any]:
        """Index verified chunk files matching given filters.

        Only verified chunk files under backend/data/chunks/ are indexed.
        """
        # Discover existing chunk files
        all_chunk_files = sorted(list(CHUNKS_DIR.glob("*.json")))
        candidate_files = []

        for cf in all_chunk_files:
            cf_id = cf.stem

            if document_id and cf_id != document_id:
                continue

            if document_ids and cf_id not in document_ids:
                continue

            if financial_year:
                # Inspect file metadata or name to verify financial year
                try:
                    with open(cf, "r", encoding="utf-8") as f:
                        meta_data = json.load(f)
                    if isinstance(meta_data, dict):
                        file_fy = meta_data.get("financial_year", "")
                        if file_fy != financial_year and financial_year not in cf_id:
                            continue
                except Exception:
                    if financial_year not in cf_id:
                        continue

            candidate_files.append(cf)

        if limit and limit > 0:
            candidate_files = candidate_files[:limit]

        results = []
        total_indexed = 0
        total_skipped = 0
        total_failed = 0

        for cf in candidate_files:
            doc_res = self.index_document_chunks(
                doc_id=cf.stem,
                force=force,
                batch_size=batch_size,
            )
            results.append(doc_res)
            total_indexed += doc_res.get("chunks_indexed", 0)
            total_skipped += doc_res.get("chunks_skipped", 0)
            total_failed += doc_res.get("chunks_failed", 0)

        total_db_records = self.get_collection().count()

        return {
            "total_documents_processed": len(candidate_files),
            "total_chunks_indexed": total_indexed,
            "total_chunks_skipped": total_skipped,
            "total_chunks_failed": total_failed,
            "total_records_in_db": total_db_records,
            "document_results": results,
            "message": (
                f"Batch indexing finished: {total_indexed} chunks indexed, "
                f"{total_skipped} skipped, {total_failed} failed across "
                f"{len(candidate_files)} documents. Total records in vector DB: {total_db_records}."
            ),
        }

    @serialized_model_work
    def similarity_search(
        self,
        question: str,
        top_k: int = 5,
        financial_year: Optional[str] = None,
        doc_type: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Perform semantic similarity search over stored document chunks.

        Uses the same embedding model configured for the collection.
        Returns matching chunks with distance, similarity score, and source metadata.
        """
        clean_question = question.strip() if question else ""
        if not clean_question:
            return {
                "question": "",
                "total_results": 0,
                "results": [],
                "financial_year_filter": financial_year,
                "doc_type_filter": doc_type,
                "message": "Search question cannot be empty.",
            }

        collection = self.get_collection()
        if self._cached_count_for is not None and self._cached_count_for[0] is collection:
            total_records = self._cached_count_for[1]
        else:
            total_records = collection.count()
            if total_records > 0:
                self._cached_count_for = (collection, total_records)
        if total_records == 0:
            return {
                "question": clean_question,
                "total_results": 0,
                "results": [],
                "financial_year_filter": financial_year,
                "doc_type_filter": doc_type,
                "message": (
                    "Vector database contains 0 indexed chunks. "
                    "Run POST /vector-store/index to index budget chunks first."
                ),
            }

        # Build ChromaDB metadata filter
        t_fy = time.perf_counter()
        clean_fy = sanitize_filter_value(financial_year)
        clean_doc_type = sanitize_filter_value(doc_type)

        where_clauses = []
        if clean_fy:
            where_clauses.append({"financial_year": {"$eq": clean_fy}})
        if clean_doc_type:
            where_clauses.append({"doc_type": {"$eq": clean_doc_type}})

        if len(where_clauses) > 1:
            where_filter = {"$and": where_clauses}
        elif len(where_clauses) == 1:
            where_filter = where_clauses[0]
        else:
            where_filter = None

        n_results = max(1, min(top_k, total_records))

        query_params: Dict[str, Any] = {
            "query_texts": [clean_question],
            "n_results": n_results,
        }
        if where_filter:
            query_params["where"] = where_filter
        record_stage("fy_filtering", elapsed_ms(t_fy), f"fy={clean_fy or 'all'}")

        t_query = time.perf_counter()
        query_res = collection.query(**query_params)
        record_stage("vector_search", elapsed_ms(t_query), f"n_results={n_results}")

        results: List[Dict[str, Any]] = []

        ids_list = query_res.get("ids", [[]])[0] if query_res.get("ids") else []
        docs_list = query_res.get("documents", [[]])[0] if query_res.get("documents") else []
        metas_list = query_res.get("metadatas", [[]])[0] if query_res.get("metadatas") else []
        distances_list = query_res.get("distances", [[]])[0] if query_res.get("distances") else []

        for i in range(len(ids_list)):
            chunk_id = ids_list[i]
            doc_text = docs_list[i] if i < len(docs_list) else ""
            meta = metas_list[i] if i < len(metas_list) and isinstance(metas_list[i], dict) else {}
            dist = distances_list[i] if i < len(distances_list) else None

            # Calculate cosine similarity score from cosine distance
            # ChromaDB cosine distance ranges from 0.0 (identical) to 2.0 (opposite)
            sim_score = None
            if dist is not None:
                sim_score = round(max(0.0, 1.0 - float(dist)), 4)
                dist = round(float(dist), 4)

            results.append({
                "chunk_id": chunk_id,
                "document_id": meta.get("document_id", "Unknown"),
                "financial_year": meta.get("financial_year"),
                "doc_type": meta.get("doc_type"),
                "title": meta.get("title"),
                "page_number": meta.get("page_number"),
                "text": doc_text,
                "distance": dist,
                "similarity_score": sim_score,
            })

        return {
            "question": clean_question,
            "total_results": len(results),
            "results": results,
            "financial_year_filter": clean_fy,
            "doc_type_filter": clean_doc_type,
            "message": f"Found {len(results)} matching chunks.",
        }
