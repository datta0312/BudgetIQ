"""Configuration for BudgetIQ Response Caching.

Configurable parameters for application-level response caching:
- Cache enable/disable flag
- Redis connection URL (optional, with in-memory TTL fallback)
- Default TTL (time-to-live) in seconds
- Max items for in-memory LRU/TTL fallback
- Namespace, prompt version, and corpus version for cache key isolation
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


class CacheConfig:
    """Central configuration for response caching.

    Values are read from environment variables or backend/.env, with safe defaults.
    """

    # Whether response caching is enabled.
    # Set CACHE_ENABLED=false to completely bypass caching.
    CACHE_ENABLED: bool = os.getenv("CACHE_ENABLED", "true").strip().lower() not in (
        "false", "0", "no", "off"
    )

    # Redis connection URL (e.g. 'redis://localhost:6379/0').
    # If not provided or if connection fails, in-memory TTL cache is used as fallback.
    REDIS_URL: str = os.getenv("REDIS_URL", "").strip()

    # Default TTL (time-to-live) for cached responses in seconds. Default: 3600 (1 hour).
    DEFAULT_TTL_SECONDS: int = int(os.getenv("CACHE_TTL_SECONDS", "3600"))

    # Maximum number of entries to store in the in-memory fallback cache.
    MAX_MEMORY_ITEMS: int = int(os.getenv("CACHE_MAX_MEMORY_ITEMS", "1000"))

    # Key namespace to prevent key collisions across environments or applications.
    CACHE_NAMESPACE: str = os.getenv("CACHE_NAMESPACE", "budgetiq:response:").strip()

    # Prompt / template version included in cache key hashing.
    # Increment this when system prompt or instruction changes.
    PROMPT_VERSION: str = os.getenv("CACHE_PROMPT_VERSION", "v1").strip()

    # Corpus / index version included in cache key hashing.
    # Increment this when new documents are ingested or indexed.
    CORPUS_VERSION: str = os.getenv("CACHE_CORPUS_VERSION", "v1").strip()

    # Socket connect and read timeout in seconds for Redis operations.
    REDIS_SOCKET_TIMEOUT: float = float(os.getenv("REDIS_SOCKET_TIMEOUT", "2.0"))

    @classmethod
    def get_ttl(cls) -> int:
        """Return validated positive TTL in seconds."""
        return max(10, cls.DEFAULT_TTL_SECONDS)

    @classmethod
    def as_dict(cls) -> dict:
        """Return current configuration as a serializable dict (excluding sensitive auth)."""
        has_redis = bool(cls.REDIS_URL)
        # Mask password if present in REDIS_URL
        masked_url = cls.REDIS_URL
        if "@" in masked_url:
            prefix = masked_url.split("@")[0]
            host_part = masked_url.split("@")[1]
            scheme = prefix.split("://")[0] if "://" in prefix else "redis"
            masked_url = f"{scheme}://***:***@{host_part}"

        return {
            "cache_enabled": cls.CACHE_ENABLED,
            "redis_configured": has_redis,
            "redis_url_masked": masked_url if has_redis else None,
            "default_ttl_seconds": cls.get_ttl(),
            "max_memory_items": cls.MAX_MEMORY_ITEMS,
            "prompt_version": cls.PROMPT_VERSION,
            "corpus_version": cls.CORPUS_VERSION,
        }
