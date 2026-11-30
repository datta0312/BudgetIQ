"""Response caching service for BudgetIQ.

Implements:
- Deterministic cache key generation combining query, financial year, top_k, reranking settings, model, and versioning.
- Singleton ResponseCache coordinator managing Redis with automatic in-memory TTL fallback.
- Granular cache metrics tracking (hits, misses, writes, errors, hit rate).
- Safe caching filters: skips errors/mocks; source-backed uncertainty has a short TTL.
"""

import re
import json
import time
import hashlib
import logging
import threading
from typing import Dict, Any, Optional, Tuple, List

from caching.config import CacheConfig
from caching.cache_backend import BaseCacheBackend, InMemoryTTLCacheBackend, RedisCacheBackend

logger = logging.getLogger("budgetiq.caching.service")


def normalize_question(question: str) -> str:
    """Normalize a user query for deterministic caching.

    Strips leading/trailing whitespace, converts to lowercase,
    collapses multiple spaces, and strips trailing punctuation.
    """
    if not question:
        return ""
    # Lowercase and strip whitespace
    q = question.strip().lower()
    # Normalize multiple whitespace characters
    q = re.sub(r"\s+", " ", q)
    # Strip terminal punctuation (question marks, exclamation marks, periods)
    q = re.sub(r"[?!.]+$", "", q).strip()
    return q


def generate_cache_key(
    question: str,
    financial_year: Optional[str] = None,
    top_k: int = 5,
    use_reranking: bool = True,
    reranking_model: Optional[str] = None,
    reranking_final_k: Optional[int] = None,
    model_name: str = "qwen/qwen3.8-27b",
    prompt_version: Optional[str] = None,
    corpus_version: Optional[str] = None,
    conversation_history: Optional[List[Dict[str, str]]] = None,
    image_id: Optional[str] = None,
    image_hash: Optional[str] = None,
) -> str:
    """Generate a deterministic, isolated SHA-256 cache key.

    Ensures:
    - Different financial years produce completely different keys.
    - Variations in top_k or reranking parameters produce different keys.
    - Model changes or prompt updates automatically invalidate previous keys.
    - Images and image hashes produce unique keys that never collide with text-only queries.
    """
    clean_q = normalize_question(question)
    clean_fy = (financial_year.strip().lower() if financial_year else "all")
    p_ver = prompt_version or CacheConfig.PROMPT_VERSION
    c_ver = corpus_version or CacheConfig.CORPUS_VERSION

    history_digest = ""
    if conversation_history:
        history_raw = json.dumps(conversation_history, sort_keys=True)
        history_digest = hashlib.sha256(history_raw.encode("utf-8")).hexdigest()[:16]

    payload = {
        "q": clean_q,
        "fy": clean_fy,
        "k": top_k,
        "rr": bool(use_reranking),
        "rr_model": reranking_model or "",
        "rr_k": reranking_final_k or 0,
        "model": model_name.strip().lower(),
        "pv": p_ver,
        "cv": c_ver,
        "hist": history_digest,
        "img_id": image_id or "",
        "img_hash": image_hash or "",
    }

    serialized = json.dumps(payload, sort_keys=True)
    digest = hashlib.sha256(serialized.encode("utf-8")).hexdigest()
    return f"{CacheConfig.CACHE_NAMESPACE}{digest}"


class ResponseCache:
    """Thread-safe application-level response cache coordinator."""

    _instance: Optional["ResponseCache"] = None
    _lock = threading.Lock()

    def __init__(self):
        self._metrics_lock = threading.Lock()
        self._hits: int = 0
        self._misses: int = 0
        self._writes: int = 0
        self._errors: int = 0

        # Choose primary and fallback backends
        self._in_memory_backend = InMemoryTTLCacheBackend(max_items=CacheConfig.MAX_MEMORY_ITEMS)
        self._redis_backend: Optional[RedisCacheBackend] = None

        if CacheConfig.REDIS_URL:
            try:
                self._redis_backend = RedisCacheBackend(
                    redis_url=CacheConfig.REDIS_URL,
                    socket_timeout=CacheConfig.REDIS_SOCKET_TIMEOUT,
                    namespace=CacheConfig.CACHE_NAMESPACE,
                )
                if not self._redis_backend.is_healthy():
                    logger.info("Redis cache backend unavailable at startup. Defaulting to in-memory TTL cache.")
            except Exception as e:
                logger.warning(f"Failed to initialize Redis cache backend: {e}. Falling back to in-memory TTL cache.")
                self._redis_backend = None

    @classmethod
    def get_instance(cls) -> "ResponseCache":
        """Return singleton instance of ResponseCache."""
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = cls()
        return cls._instance

    @classmethod
    def reset_instance(cls) -> None:
        """Reset the singleton instance (useful for test isolation)."""
        with cls._lock:
            cls._instance = None

    @property
    def active_backend(self) -> BaseCacheBackend:
        """Return the active cache backend (Redis if available and healthy, else in-memory)."""
        if self._redis_backend and self._redis_backend.is_healthy():
            return self._redis_backend
        return self._in_memory_backend

    def is_cache_enabled(self) -> bool:
        """Return whether caching is enabled."""
        return CacheConfig.CACHE_ENABLED

    def get_response(self, cache_key: str) -> Optional[Dict[str, Any]]:
        """Look up response by cache key.

        Returns:
            Cached response dictionary if found and valid, None otherwise.
        """
        if not self.is_cache_enabled():
            return None

        backend = self.active_backend
        try:
            cached_data = backend.get(cache_key)
            with self._metrics_lock:
                if cached_data is not None:
                    self._hits += 1
                    logger.debug(f"Cache HIT for key: {cache_key[:32]}...")
                    return cached_data
                else:
                    self._misses += 1
                    logger.debug(f"Cache MISS for key: {cache_key[:32]}...")
                    return None
        except Exception as e:
            logger.warning(f"Error reading from cache backend ({backend.backend_type}): {e}")
            with self._metrics_lock:
                self._errors += 1
                self._misses += 1
            return None

    def set_response(
        self,
        cache_key: str,
        response_data: Dict[str, Any],
        ttl_seconds: Optional[int] = None,
    ) -> bool:
        """Save a successful RAG response into the cache."""
        if not self.is_cache_enabled():
            return False

        if not self.should_cache_response(response_data):
            return False

        ttl = ttl_seconds if ttl_seconds is not None else CacheConfig.get_ttl()
        # A genuine, source-backed answer may correctly include uncertainty.
        # Avoid rerunning the identical retrieval/generation immediately, without
        # retaining that result for the full normal answer TTL.
        if self._has_uncertainty(response_data):
            ttl = min(ttl, 30)
        backend = self.active_backend

        try:
            # Stamp cache metadata on stored copy
            stamped_data = dict(response_data)
            stamped_data["cached"] = True
            stamped_data["cached_at"] = time.time()

            success = backend.set(cache_key, stamped_data, ttl_seconds=ttl)
            with self._metrics_lock:
                if success:
                    self._writes += 1
                    logger.debug(f"Cache WRITE success for key: {cache_key[:32]}... (TTL: {ttl}s)")
                else:
                    self._errors += 1
            return success
        except Exception as e:
            logger.warning(f"Error writing to cache backend ({backend.backend_type}): {e}")
            with self._metrics_lock:
                self._errors += 1
            return False

    def should_cache_response(self, response: Dict[str, Any]) -> bool:
        """Determine whether a response is valid and eligible for caching.

        Rules:
        - Must be a dictionary.
        - Must have a non-empty 'answer'.
        - Mode must be 'rag' (do not cache mock evaluation responses).
        - Must not be an error response.
        - Source-backed uncertainty is cached briefly; provider failures are not.
        """
        if not isinstance(response, dict):
            return False

        mode = response.get("mode")
        if mode not in ("rag", "vision"):
            return False

        if response.get("is_error") or response.get("error"):
            return False

        answer = response.get("answer", "").strip()
        if not answer:
            return False

        has_image = bool(response.get("has_image_context") or response.get("image_id"))
        sources = response.get("sources", [])

        # For text-only RAG, empty sources indicate insufficient context -> do not cache
        if not has_image and not sources:
            return False

        if "unable to generate an answer" in answer.lower():
            return False

        return True

    @staticmethod
    def _has_uncertainty(response: Dict[str, Any]) -> bool:
        phrases = [
            "do not contain enough information",
            "cannot be verified from the provided documents",
            "cannot be determined from the image",
            "no relevant budget documents",
        ]
        return any(phrase in response.get("answer", "").lower() for phrase in phrases)

    def delete(self, cache_key: str) -> bool:
        """Delete an entry from active backend."""
        try:
            return self.active_backend.delete(cache_key)
        except Exception as e:
            logger.warning(f"Error deleting cache key '{cache_key}': {e}")
            with self._metrics_lock:
                self._errors += 1
            return False

    def clear(self) -> bool:
        """Clear all cached responses across backends."""
        success = True
        try:
            mem_ok = self._in_memory_backend.clear()
            redis_ok = self._redis_backend.clear() if self._redis_backend else True
            success = mem_ok and redis_ok
        except Exception as e:
            logger.warning(f"Error clearing cache: {e}")
            success = False

        with self._metrics_lock:
            # We preserve total hit/miss metrics or reset them? Reset metrics on clear is clean
            self._writes = 0
        return success

    def get_metrics(self) -> Dict[str, Any]:
        """Return comprehensive cache performance metrics.

        Note: Does NOT expose cached answer contents.
        """
        with self._metrics_lock:
            total_requests = self._hits + self._misses
            hit_rate = (
                round((self._hits / total_requests) * 100, 2)
                if total_requests > 0
                else 0.0
            )
            backend = self.active_backend
            backend_type = backend.backend_type
            backend_healthy = backend.is_healthy()
            entry_count = backend.count()

            return {
                "cache_enabled": self.is_cache_enabled(),
                "backend_type": backend_type,
                "backend_connected": backend_healthy,
                "hits": self._hits,
                "misses": self._misses,
                "total_requests": total_requests,
                "hit_rate_percentage": hit_rate,
                "writes": self._writes,
                "errors": self._errors,
                "entry_count": entry_count,
                "default_ttl_seconds": CacheConfig.get_ttl(),
            }


def get_cache_instance() -> ResponseCache:
    """Return the singleton ResponseCache instance."""
    return ResponseCache.get_instance()
