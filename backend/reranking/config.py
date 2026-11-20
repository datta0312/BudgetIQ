"""Reranking configuration for BudgetIQ.

All configurable parameters for the two-stage retrieval pipeline.
Values can be overridden via environment variables or backend/.env.
"""

import os
from pathlib import Path
from dotenv import load_dotenv

BACKEND_DIR = Path(__file__).resolve().parent.parent
ENV_FILE = BACKEND_DIR / ".env"

if ENV_FILE.exists():
    load_dotenv(dotenv_path=ENV_FILE, override=False)
else:
    load_dotenv(override=False)


class RerankingConfig:
    """Central configuration for cross-encoder reranking.

    All values are read from environment variables on first access,
    allowing runtime configuration without code changes.
    """

    # Whether reranking is enabled at all.
    # Set RERANKING_ENABLED=false in .env to bypass reranking.
    RERANKING_ENABLED: bool = os.getenv("RERANKING_ENABLED", "true").strip().lower() not in (
        "false", "0", "no", "off"
    )

    # Cross-encoder model to use. Must be a valid Sentence Transformers cross-encoder.
    # Override with RERANKING_MODEL=cross-encoder/ms-marco-TinyBERT-L-2-v2 for a faster variant.
    CROSS_ENCODER_MODEL: str = os.getenv(
        "RERANKING_MODEL",
        "cross-encoder/ms-marco-MiniLM-L-6-v2",
    ).strip()

    # Number of candidate chunks to retrieve from ChromaDB in Stage 1.
    # This is the pool that the cross-encoder re-scores.
    INITIAL_RETRIEVAL_K: int = int(os.getenv("RERANKING_INITIAL_K", "20"))

    # Number of top-ranked chunks to pass to the LLM after reranking.
    # Must be <= INITIAL_RETRIEVAL_K.
    FINAL_CONTEXT_K: int = int(os.getenv("RERANKING_FINAL_K", "6"))

    # Maximum number of chunks allowed in final context (upper guard).
    MAX_FINAL_K: int = 8

    # Minimum number of chunks to always pass to the LLM (lower guard).
    MIN_FINAL_K: int = 3

    @classmethod
    def get_initial_k(cls) -> int:
        """Return validated initial retrieval count."""
        k = max(5, cls.INITIAL_RETRIEVAL_K)
        return min(k, 50)  # ChromaDB upper limit guard

    @classmethod
    def get_final_k(cls) -> int:
        """Return validated final context chunk count."""
        k = max(cls.MIN_FINAL_K, cls.FINAL_CONTEXT_K)
        return min(k, cls.MAX_FINAL_K)

    @classmethod
    def as_dict(cls) -> dict:
        """Return current configuration as a serializable dict."""
        return {
            "reranking_enabled": cls.RERANKING_ENABLED,
            "cross_encoder_model": cls.CROSS_ENCODER_MODEL,
            "initial_retrieval_k": cls.get_initial_k(),
            "final_context_k": cls.get_final_k(),
        }
