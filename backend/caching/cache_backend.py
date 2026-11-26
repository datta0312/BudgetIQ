"""Cache backend implementations for BudgetIQ Response Caching.

Provides:
- BaseCacheBackend: abstract interface for cache backends
- RedisCacheBackend: Redis-backed cache with automatic JSON serialization and connection guarding
- InMemoryTTLCacheBackend: thread-safe in-memory cache with TTL expiration and LRU/FIFO eviction
"""

import time
import json
import logging
import threading
import os
from abc import ABC, abstractmethod
from typing import Optional, Dict, Any

logger = logging.getLogger("budgetiq.caching.backend")


class BaseCacheBackend(ABC):
    """Abstract base interface for response cache backends."""

    @abstractmethod
    def get(self, key: str) -> Optional[Dict[str, Any]]:
        """Retrieve a cached dictionary by key. Returns None on cache miss or error."""
        pass

    @abstractmethod
    def set(self, key: str, value: Dict[str, Any], ttl_seconds: int) -> bool:
        """Store a dictionary with a time-to-live in seconds. Returns True on success."""
        pass

    @abstractmethod
    def delete(self, key: str) -> bool:
        """Remove a cached entry. Returns True if removed or not found."""
        pass

    @abstractmethod
    def clear(self) -> bool:
        """Clear all entries in this cache. Returns True on success."""
        pass

    @abstractmethod
    def count(self) -> int:
        """Return the number of stored non-expired entries."""
        pass

    @abstractmethod
    def is_healthy(self) -> bool:
        """Return True if backend is healthy and responding to probes."""
        pass

    @property
    @abstractmethod
    def backend_type(self) -> str:
        """Identifier for backend type: 'redis' or 'in-memory'."""
        pass


class InMemoryTTLCacheBackend(BaseCacheBackend):
    """Thread-safe in-memory cache with per-item TTL expiration and eviction."""

    def __init__(self, max_items: int = 1000):
        self.max_items = max_items
        self.max_bytes = max(1024, int(os.getenv("CACHE_MAX_MEMORY_BYTES", str(8 * 1024 * 1024))))
        self._lock = threading.RLock()
        self._store: Dict[str, Dict[str, Any]] = {}

    @property
    def backend_type(self) -> str:
        return "in-memory"

    def is_healthy(self) -> bool:
        return True

    def _purge_expired_locked(self) -> None:
        """Remove expired entries (must be called with self._lock held)."""
        now = time.time()
        expired = [k for k, entry in self._store.items() if entry["expires_at"] <= now]
        for k in expired:
            self._store.pop(k, None)

    def get(self, key: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            entry = self._store.get(key)
            if not entry:
                return None

            now = time.time()
            if entry["expires_at"] <= now:
                self._store.pop(key, None)
                return None

            # Return a shallow/safe copy to prevent external mutation of cached dict
            return json.loads(entry["value"])

    def set(self, key: str, value: Dict[str, Any], ttl_seconds: int) -> bool:
        with self._lock:
            now = time.time()
            self._purge_expired_locked()

            serialized = json.dumps(value, ensure_ascii=False).encode("utf-8")
            if len(serialized) > self.max_bytes:
                return False
            self._store.pop(key, None)
            while self._store and (len(self._store) >= self.max_items or
                    sum(len(item["value"]) for item in self._store.values()) + len(serialized) > self.max_bytes):
                oldest_key = min(self._store, key=lambda k: self._store[k]["created_at"])
                self._store.pop(oldest_key)

            # Evict oldest entry if at capacity
            if len(self._store) >= self.max_items and key not in self._store:
                oldest_key = min(self._store.keys(), key=lambda k: self._store[k]["created_at"])
                self._store.pop(oldest_key, None)

            self._store[key] = {
                "value": serialized,  # bounded immutable bytes; decode only on a cache hit
                "created_at": now,
                "expires_at": now + max(1, ttl_seconds),
            }
            return True

    def delete(self, key: str) -> bool:
        with self._lock:
            self._store.pop(key, None)
            return True

    def clear(self) -> bool:
        with self._lock:
            self._store.clear()
            return True

    def count(self) -> int:
        with self._lock:
            self._purge_expired_locked()
            return len(self._store)


class RedisCacheBackend(BaseCacheBackend):
    """Redis-backed cache backend with connection pooling and graceful error recovery."""

    def __init__(self, redis_url: str, socket_timeout: float = 2.0, namespace: str = ""):
        self.redis_url = redis_url
        self.socket_timeout = socket_timeout
        self.namespace = namespace
        self._client = None
        self._is_connected = False
        self._init_client()

    @property
    def backend_type(self) -> str:
        return "redis"

    def _init_client(self) -> None:
        """Initialize Redis connection client with timeout safety."""
        if not self.redis_url:
            self._is_connected = False
            return

        try:
            import redis

            self._client = redis.from_url(
                self.redis_url,
                socket_timeout=self.socket_timeout,
                socket_connect_timeout=self.socket_timeout,
                decode_responses=True,
            )
            # Test ping
            self._client.ping()
            self._is_connected = True
            logger.info("Connected to Redis cache successfully.")
        except Exception as e:
            logger.warning(
                f"Could not connect to Redis at '{self.redis_url}': {e}. "
                "Application will operate with fallback."
            )
            self._client = None
            self._is_connected = False

    def is_healthy(self) -> bool:
        if not self._client:
            return False
        try:
            return bool(self._client.ping())
        except Exception:
            return False

    def get(self, key: str) -> Optional[Dict[str, Any]]:
        if not self._client:
            return None
        try:
            raw = self._client.get(key)
            if raw is None:
                return None
            return json.loads(raw)
        except Exception as e:
            logger.warning(f"Redis get failed for key '{key}': {e}")
            return None

    def set(self, key: str, value: Dict[str, Any], ttl_seconds: int) -> bool:
        if not self._client:
            return False
        try:
            payload = json.dumps(value, ensure_ascii=False)
            self._client.setex(key, max(1, ttl_seconds), payload)
            return True
        except Exception as e:
            logger.warning(f"Redis set failed for key '{key}': {e}")
            return False

    def delete(self, key: str) -> bool:
        if not self._client:
            return False
        try:
            self._client.delete(key)
            return True
        except Exception as e:
            logger.warning(f"Redis delete failed for key '{key}': {e}")
            return False

    def clear(self) -> bool:
        if not self._client:
            return False
        try:
            pattern = f"{self.namespace}*" if self.namespace else "*"
            keys = self._client.keys(pattern)
            if keys:
                self._client.delete(*keys)
            return True
        except Exception as e:
            logger.warning(f"Redis clear failed for pattern '{pattern}': {e}")
            return False

    def count(self) -> int:
        if not self._client:
            return 0
        try:
            pattern = f"{self.namespace}*" if self.namespace else "*"
            keys = self._client.keys(pattern)
            return len(keys)
        except Exception as e:
            logger.warning(f"Redis count keys failed: {e}")
            return 0
