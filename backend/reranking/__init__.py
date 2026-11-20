"""Reranking module for BudgetIQ – Cross-Encoder-based two-stage retrieval.

Provides:
- CrossEncoderReranker: loads and runs the cross-encoder model once per process.
- RerankingConfig: configurable retrieval and model settings.
- Utility helpers for integrating reranking into the RAG pipeline.
"""

from reranking.reranker import CrossEncoderReranker, get_reranker_instance
from reranking.config import RerankingConfig

__all__ = ["CrossEncoderReranker", "get_reranker_instance", "RerankingConfig"]
