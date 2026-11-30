"""Cross-Encoder Reranker for BudgetIQ.

Implements a singleton cross-encoder that scores (question, chunk) pairs and
re-orders retrieved ChromaDB chunks by relevance before they reach the LLM.

Design principles:
- Model is loaded exactly once per process (singleton pattern).
- Lazy-loading: model loads on first call, not on import.
- Explicit error handling: loading failures are reported, not silently swallowed.
- Metadata is preserved verbatim through sorting; no field is dropped.
- CPU execution is the default; GPU is used automatically if available.
"""

import time
import logging
import os
import threading
from runtime_resources import serialized_model_work, log_memory
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple

from reranking.config import RerankingConfig
from local_onnx import is_onnx_backend

logger = logging.getLogger("budgetiq.reranking.reranker")


class CrossEncoderReranker:
    """Singleton cross-encoder reranker using Sentence Transformers CrossEncoder.

    Usage:
        reranker = CrossEncoderReranker.get_instance()
        reranked, metrics = reranker.rerank(question, chunks, top_k=6)
    """

    _instance: Optional["CrossEncoderReranker"] = None
    _instance_lock = threading.Lock()
    _model = None  # Shared across all instances (class-level cache)
    _load_error: Optional[str] = None  # Captured error message if model loading fails
    _model_name: Optional[str] = None  # Track which model is currently loaded

    def __init__(self, model_name: Optional[str] = None):
        self._configured_model = model_name or RerankingConfig.CROSS_ENCODER_MODEL

    # ------------------------------------------------------------------
    # Singleton access
    # ------------------------------------------------------------------

    @classmethod
    def get_instance(cls) -> "CrossEncoderReranker":
        """Return the singleton CrossEncoderReranker instance."""
        if cls._instance is None:
            with cls._instance_lock:
                if cls._instance is None:
                    cls._instance = cls()
        return cls._instance

    # ------------------------------------------------------------------
    # Model loading (lazy, once per process)
    # ------------------------------------------------------------------

    @serialized_model_work
    def _ensure_model_loaded(self) -> bool:
        """Lazy-load the cross-encoder model if not already loaded.

        Returns True if the model is ready, False if loading failed.
        Sets _load_error on failure so callers can surface a clear message.
        """
        # Already loaded successfully
        if CrossEncoderReranker._model is not None:
            return True

        # Previously failed — do not retry repeatedly
        if CrossEncoderReranker._load_error is not None:
            return False

        model_name = self._configured_model
        from local_onnx import (
            is_onnx_backend,
            verify_onnx_model_ready,
            allow_hf_runtime_download,
            CrossEncoder as OnnxCrossEncoder,
        )
        if is_onnx_backend():
            if model_name != "cross-encoder/ms-marco-MiniLM-L-6-v2":
                raise RuntimeError("ONNX artifacts are validated only for the existing Cross-Encoder")
            try:
                verify_onnx_model_ready("reranking")
            except Exception as onnx_err:
                logger.error(str(onnx_err))
                CrossEncoderReranker._load_error = str(onnx_err)
                return False
            CrossEncoderReranker._model = OnnxCrossEncoder()
            CrossEncoderReranker._model_name = model_name
            return True
        backend_dir = Path(__file__).resolve().parent.parent
        local_model_path = backend_dir / "models" / model_name
        log_memory("before_reranker_import")

        try:
            has_local_weights = (local_model_path / "config.json").exists() and (
                (local_model_path / "model.safetensors").exists() or (local_model_path / "pytorch_model.bin").exists()
            )
            if not has_local_weights and not allow_hf_runtime_download():
                msg = (
                    f"Runtime Hugging Face download blocked (ALLOW_HF_RUNTIME_DOWNLOAD=false) and local weights "
                    f"were not found at '{local_model_path}'. Run 'python prepare_onnx_deployment.py' and use INFERENCE_BACKEND=onnx."
                )
                logger.error(msg)
                CrossEncoderReranker._load_error = msg
                return False

            from sentence_transformers.cross_encoder import CrossEncoder  # type: ignore

            if has_local_weights:
                logger.info(f"Loading Cross-Encoder model from local directory: {local_model_path}")
                CrossEncoderReranker._model = CrossEncoder(str(local_model_path), max_length=512, device="cpu")
            else:
                logger.info(f"Local model not found at {local_model_path}. Retrieving from online HuggingFace Hub...")
                loaded_model = CrossEncoder(model_name, max_length=512, device="cpu")
                try:
                    local_model_path.mkdir(parents=True, exist_ok=True)
                    loaded_model.save(str(local_model_path))
                    logger.info(f"Model retrieved from online and saved locally to {local_model_path}")
                except Exception as save_err:
                    logger.warning(f"Could not persist model locally to {local_model_path}: {save_err}")
                CrossEncoderReranker._model = loaded_model

            CrossEncoderReranker._model_name = model_name
            logger.info(f"Cross-Encoder model '{model_name}' loaded successfully.")
            log_memory("reranker_loaded")
            return True

        except MemoryError:
            raise
        except ImportError as ie:
            msg = (
                f"sentence-transformers is not installed or the CrossEncoder class is unavailable: {ie}. "
                "Run: pip install sentence-transformers>=3.0.0"
            )
            logger.error(msg)
            CrossEncoderReranker._load_error = msg
            return False

        except OSError as oe:
            msg = (
                f"Cross-Encoder model '{model_name}' could not be downloaded or found on disk: {oe}. "
                "Ensure internet access is available on first run, or pre-download the model."
            )
            logger.error(msg)
            CrossEncoderReranker._load_error = msg
            return False

        except Exception as e:
            if "out of memory" in str(e).lower() or "cannot allocate memory" in str(e).lower():
                log_memory("reranker_allocation_failed")
                raise RuntimeError("Insufficient memory for reranking. Increase backend RAM.") from e
            msg = f"Unexpected error loading Cross-Encoder model '{model_name}': {e}"
            logger.error(msg)
            CrossEncoderReranker._load_error = msg
            return False

    # ------------------------------------------------------------------
    # Core reranking logic
    # ------------------------------------------------------------------

    @serialized_model_work
    def rerank(
        self,
        question: str,
        chunks: List[Dict[str, Any]],
        top_k: Optional[int] = None,
    ) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
        """Rerank a list of retrieved chunks by cross-encoder relevance score.

        Args:
            question: The user's query string.
            chunks: List of chunk dicts from ChromaDB similarity search.
                    Each dict must include 'text' and all original metadata fields.
            top_k: Number of chunks to select after reranking. Defaults to
                   RerankingConfig.get_final_k().

        Returns:
            Tuple of:
              - List of top_k chunk dicts, sorted by cross-encoder score descending.
                Each chunk gains a 'cross_encoder_score' field.
              - Performance metrics dict:
                  reranking_time_seconds, chunks_in, chunks_out,
                  model_name, top_scores, model_ready
        """
        final_k = top_k if top_k is not None else RerankingConfig.get_final_k()
        metrics: Dict[str, Any] = {
            "reranking_time_seconds": 0.0,
            "chunks_in": len(chunks),
            "chunks_out": 0,
            "model_name": self._configured_model,
            "model_ready": False,
            "top_scores": [],
            "error": None,
        }

        if not chunks:
            return [], metrics

        model_ready = self._ensure_model_loaded()
        metrics["model_ready"] = model_ready

        if not model_ready:
            # Reranking unavailable — return original order, truncated to final_k
            error_msg = CrossEncoderReranker._load_error or "Cross-Encoder model failed to load."
            raise RuntimeError(f"Required Cross-Encoder unavailable: {error_msg}")

        # Build (question, passage) pairs — one per chunk
        pairs: List[Tuple[str, str]] = []
        for chunk in chunks:
            text = chunk.get("text", "").strip()
            pairs.append((question, text))

        # Score all pairs in bounded batches
        # Measured with all 20 candidates: batch 1 is faster on one CPU thread
        # and uses less transient memory; model and ranking are unchanged.
        default_batch = "1" if is_onnx_backend() else "2"
        batch_size = max(1, int(os.getenv("RERANKING_BATCH_SIZE", default_batch)))
        t0 = time.perf_counter()
        try:
            scores = CrossEncoderReranker._model.predict(
                pairs, batch_size=batch_size,
                show_progress_bar=False,
            )
        except MemoryError:
            raise
        except Exception as e:
            logger.error(f"Cross-Encoder inference failed: {e}")
            if "out of memory" in str(e).lower() or "cannot allocate memory" in str(e).lower():
                log_memory("reranker_inference_allocation_failed")
                raise RuntimeError("Insufficient memory for reranking. Increase backend RAM.") from e
            raise RuntimeError(f"Required Cross-Encoder inference failed: {e}") from e

        reranking_time = round(time.perf_counter() - t0, 4)
        metrics["reranking_time_seconds"] = reranking_time

        # Attach scores to chunks WITHOUT modifying caller's originals
        scored: List[Tuple[float, Dict[str, Any]]] = []
        for score, chunk in zip(scores, chunks):
            chunk_copy = dict(chunk)  # shallow copy to avoid mutating caller's dict
            chunk_copy["cross_encoder_score"] = round(float(score), 6)
            scored.append((float(score), chunk_copy))

        # Sort descending by cross-encoder score
        scored.sort(key=lambda x: x[0], reverse=True)

        # Select top-k
        top_scored = scored[:final_k]

        result_chunks = [chunk for _, chunk in top_scored]
        top_scores = [round(s, 4) for s, _ in top_scored]

        metrics["chunks_out"] = len(result_chunks)
        metrics["top_scores"] = top_scores

        logger.info(
            f"Reranking: {len(chunks)} → {len(result_chunks)} chunks in {reranking_time}s. "
            f"Top scores: {top_scores[:3]}"
        )

        return result_chunks, metrics

    # ------------------------------------------------------------------
    # Status helpers
    # ------------------------------------------------------------------

    @property
    def is_model_loaded(self) -> bool:
        """True if the model is currently loaded and ready."""
        return CrossEncoderReranker._model is not None

    @property
    def load_error(self) -> Optional[str]:
        """Return the model loading error message, or None if loaded successfully."""
        return CrossEncoderReranker._load_error

    @property
    def model_name(self) -> str:
        """Return the configured model name."""
        return self._configured_model

    def get_status(self) -> Dict[str, Any]:
        """Return current reranker status suitable for API responses."""
        return {
            "reranking_enabled": RerankingConfig.RERANKING_ENABLED,
            "model_name": self._configured_model,
            "model_loaded": self.is_model_loaded,
            "load_error": self.load_error,
            "initial_retrieval_k": RerankingConfig.get_initial_k(),
            "final_context_k": RerankingConfig.get_final_k(),
        }


    @classmethod
    @serialized_model_work
    def release_resources(cls) -> None:
        """Drop loaded cross-encoder reference before spawning isolated subprocesses."""
        cls._model = None
        cls._model_name = None


def get_reranker_instance() -> CrossEncoderReranker:
    """Module-level convenience accessor for the singleton reranker."""
    return CrossEncoderReranker.get_instance()
