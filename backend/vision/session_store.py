"""Session and image context store for multi-turn conversational image QA.

Key capabilities:
- Cryptographic session authorization (session_token prevents unauthorized access to conversation_id)
- Multi-image support: tracks active image while allowing explicit image_id targeting
- Dual-mode persistence: Redis session store with thread-safe in-memory TTL fallback
- Automatic TTL expiration and disk file cleanup
"""

import time
import json
import secrets
import logging
import threading
import os
from copy import deepcopy
from abc import ABC, abstractmethod
from typing import Dict, Any, Optional, List, Tuple
from pathlib import Path

from vision.config import VisionConfig
from caching.config import CacheConfig

logger = logging.getLogger("budgetiq.vision.session")


class BaseSessionStore(ABC):
    """Abstract interface for storing multi-turn image conversation sessions."""

    @abstractmethod
    def get(self, conversation_id: str) -> Optional[Dict[str, Any]]:
        """Retrieve a session by conversation_id."""
        pass

    @abstractmethod
    def set(self, conversation_id: str, data: Dict[str, Any], ttl_seconds: int) -> bool:
        """Save a session with TTL."""
        pass

    @abstractmethod
    def delete(self, conversation_id: str) -> bool:
        """Delete a session."""
        pass

    @abstractmethod
    def cleanup_expired(self) -> int:
        """Purge expired sessions."""
        pass


class InMemorySessionStore(BaseSessionStore):
    """Thread-safe in-memory session store with TTL."""

    def __init__(self):
        self._lock = threading.RLock()
        self._store: Dict[str, Dict[str, Any]] = {}

    def get(self, conversation_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            entry = self._store.get(conversation_id)
            if not entry:
                return None
            if entry["expires_at"] <= time.time():
                self._store.pop(conversation_id, None)
                return None
            return json.loads(entry["data"])

    def set(self, conversation_id: str, data: Dict[str, Any], ttl_seconds: int) -> bool:
        with self._lock:
            now = time.time()
            self.cleanup_expired()
            encoded = json.dumps(data, ensure_ascii=False).encode("utf-8")
            used = sum(len(v["data"]) for k, v in self._store.items() if k != conversation_id)
            limit = int(os.getenv("SESSION_MAX_MEMORY_BYTES", str(8 * 1024 * 1024)))
            if used + len(encoded) > limit or (conversation_id not in self._store and len(self._store) >= 256):
                raise RuntimeError("Session capacity reached; retry after inactive sessions expire")
            self._store[conversation_id] = {
                "data": encoded,
                "expires_at": now + max(1, ttl_seconds),
                "created_at": now,
            }
            return True

    def delete(self, conversation_id: str) -> bool:
        with self._lock:
            self._store.pop(conversation_id, None)
            return True

    def cleanup_expired(self) -> int:
        with self._lock:
            now = time.time()
            expired = [k for k, v in self._store.items() if v["expires_at"] <= now]
            for k in expired:
                self._store.pop(k, None)
            return len(expired)


class RedisSessionStore(BaseSessionStore):
    """Redis-backed session store for multi-server production deployments."""

    def __init__(self, redis_url: str, namespace: str):
        self.redis_url = redis_url
        self.namespace = namespace
        self._client = None
        self._init_client()

    def _init_client(self) -> None:
        try:
            import redis
            self._client = redis.from_url(
                self.redis_url,
                socket_timeout=2.0,
                socket_connect_timeout=2.0,
                decode_responses=True,
            )
            self._client.ping()
            logger.info("Vision session store connected to Redis.")
        except Exception as e:
            logger.warning(f"Vision session store Redis connection failed: {e}. Falling back to memory.")
            self._client = None

    def is_healthy(self) -> bool:
        if not self._client:
            return False
        try:
            return bool(self._client.ping())
        except Exception:
            return False

    def _key(self, conversation_id: str) -> str:
        return f"{self.namespace}{conversation_id}"

    def get(self, conversation_id: str) -> Optional[Dict[str, Any]]:
        if not self._client:
            return None
        try:
            raw = self._client.get(self._key(conversation_id))
            if not raw:
                return None
            return json.loads(raw)
        except Exception as e:
            logger.warning(f"Redis session get failed: {e}")
            return None

    def set(self, conversation_id: str, data: Dict[str, Any], ttl_seconds: int) -> bool:
        if not self._client:
            return False
        try:
            serialized = json.dumps(data, ensure_ascii=False)
            self._client.setex(self._key(conversation_id), max(1, ttl_seconds), serialized)
            return True
        except Exception as e:
            logger.warning(f"Redis session set failed: {e}")
            return False

    def delete(self, conversation_id: str) -> bool:
        if not self._client:
            return False
        try:
            self._client.delete(self._key(conversation_id))
            return True
        except Exception as e:
            logger.warning(f"Redis session delete failed: {e}")
            return False

    def cleanup_expired(self) -> int:
        # Redis handles key expiration natively via TTL
        return 0


class ImageSessionManager:
    """Singleton session coordinator managing image states and secure token validation."""

    _instance: Optional["ImageSessionManager"] = None
    _lock = threading.Lock()

    def __init__(self):
        self._mem_store = InMemorySessionStore()
        self._redis_store: Optional[RedisSessionStore] = None
        self._image_tokens_lock = threading.Lock()
        self._image_tokens: Dict[str, Tuple[str, float]] = {}

        if CacheConfig.REDIS_URL:
            try:
                r_store = RedisSessionStore(
                    redis_url=CacheConfig.REDIS_URL,
                    namespace=VisionConfig.SESSION_NAMESPACE,
                )
                if r_store.is_healthy():
                    self._redis_store = r_store
            except Exception as e:
                logger.warning(f"Failed to initialize Redis vision store: {e}")
                self._redis_store = None

    @classmethod
    def get_instance(cls) -> "ImageSessionManager":
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = cls()
        return cls._instance

    @classmethod
    def reset_instance(cls) -> None:
        """Reset singleton for clean unit test runs."""
        with cls._lock:
            cls._instance = None

    @property
    def store(self) -> BaseSessionStore:
        if self._redis_store and self._redis_store.is_healthy():
            return self._redis_store
        return self._mem_store

    def get_or_create_session(
        self,
        conversation_id: Optional[str] = None,
        session_token: Optional[str] = None,
    ) -> Tuple[Dict[str, Any], str]:
        """Fetch or create a conversation session, enforcing session_token ownership checks.

        Returns:
            tuple of (session_data: dict, verified_session_token: str)

        Raises:
            PermissionError: If conversation_id exists but session_token does not match.
        """
        now = time.time()
        c_id = conversation_id.strip() if conversation_id else f"conv-{secrets.token_hex(8)}"

        existing = self.store.get(c_id)
        if existing:
            stored_token = existing.get("session_token", "")
            # Security verification: If stored token exists and incoming token doesn't match, block access!
            if stored_token and (not session_token or not secrets.compare_digest(stored_token, session_token)):
                logger.warning(f"Unauthorized access attempt to conversation '{c_id}'.")
                raise PermissionError("Access denied: Invalid session authorization token.")

            # If existing session had no token (legacy), bind incoming or generate new
            token_to_use = stored_token or session_token or secrets.token_urlsafe(32)
            existing["session_token"] = token_to_use
            existing["updated_at"] = now
            self.store.set(c_id, existing, ttl_seconds=VisionConfig.SESSION_TTL_SECONDS)
            return existing, token_to_use

        # Create fresh session
        token = session_token or secrets.token_urlsafe(32)
        new_session = {
            "conversation_id": c_id,
            "session_token": token,
            "active_image_id": None,
            "images": {},
            "turns": [],
            "created_at": now,
            "updated_at": now,
        }
        self.store.set(c_id, new_session, ttl_seconds=VisionConfig.SESSION_TTL_SECONDS)
        return new_session, token

    def register_image(
        self,
        conversation_id: str,
        image_id: str,
        filename: str,
        mime_type: str,
        file_size: int,
        sha256: str,
        data_url: str,
        file_path: str,
        structured_analysis: str,
        session_token: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Register an uploaded image inside a conversation session."""
        session, token = self.get_or_create_session(conversation_id, session_token)

        image_entry = {
            "image_id": image_id,
            "filename": filename,
            "mime_type": mime_type,
            "file_size": file_size,
            "sha256": sha256,
            # Image bytes are already on disk. Never duplicate base64 in sessions.
            "file_path": file_path,
            "structured_analysis": structured_analysis,
            "uploaded_at": time.time(),
        }

        session["images"][image_id] = image_entry
        session["active_image_id"] = image_id  # Update active image
        session["updated_at"] = time.time()

        # Track ownership token for image
        with self._image_tokens_lock:
            now = time.time()
            self._image_tokens = {k: v for k, v in self._image_tokens.items() if v[1] > now}
            self._image_tokens[image_id] = (token, now + VisionConfig.SESSION_TTL_SECONDS)

        if self._redis_store and self._redis_store.is_healthy() and self._redis_store._client:
            try:
                self._redis_store._client.setex(
                    f"budgetiq:imgtoken:{image_id}",
                    VisionConfig.SESSION_TTL_SECONDS,
                    token,
                )
            except Exception:
                pass

        self.store.set(conversation_id, session, ttl_seconds=VisionConfig.SESSION_TTL_SECONDS)
        return image_entry

    def verify_image_ownership(self, image_id: str, session_token: Optional[str]) -> bool:
        """Verify that the caller possesses the session_token that owns this image_id."""
        expected_token = None
        if self._redis_store and self._redis_store.is_healthy() and self._redis_store._client:
            try:
                expected_token = self._redis_store._client.get(f"budgetiq:imgtoken:{image_id}")
            except Exception:
                pass

        if not expected_token:
            with self._image_tokens_lock:
                entry = self._image_tokens.get(image_id)
                expected_token = entry[0] if entry and entry[1] > time.time() else None

        # If image was registered with a token, require exact match
        if expected_token:
            if not session_token or session_token != expected_token:
                return False

        return bool(expected_token)

    def get_image_context(
        self,
        conversation_id: str,
        image_id: Optional[str] = None,
        session_token: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        """Retrieve image context from session, checking ownership and targeting specific image_id."""
        existing = self.store.get(conversation_id)
        if not existing:
            return None

        # Ownership authorization check
        stored_token = existing.get("session_token", "")
        if stored_token and (not session_token or not secrets.compare_digest(stored_token, session_token)):
            logger.warning(f"Unauthorized image lookup in conversation '{conversation_id}'.")
            raise PermissionError("Access denied: Invalid session authorization token.")

        images = existing.get("images", {})
        if not images:
            return None

        # If image_id is explicitly requested, fetch that specific image
        if image_id and image_id in images:
            return images[image_id]

        # Otherwise fallback to active_image_id
        active_id = existing.get("active_image_id")
        if active_id and active_id in images:
            return images[active_id]

        # If active_id not found, return most recently uploaded image
        return next(iter(images.values())) if images else None

    def record_turn(
        self,
        conversation_id: str,
        image_id: Optional[str],
        question: str,
        answer: str,
        session_token: Optional[str] = None,
    ) -> None:
        """Record a completed QA turn to conversation memory."""
        try:
            session, _ = self.get_or_create_session(conversation_id, session_token)
            turn = {
                "turn_id": f"turn-{int(time.time() * 1000)}",
                "image_id": image_id or session.get("active_image_id"),
                "question": question,
                "answer": answer,
                "timestamp": time.time(),
            }
            session["turns"].append(turn)
            # Keep last 15 turns in memory to avoid token window overflow
            if len(session["turns"]) > 15:
                session["turns"] = session["turns"][-15:]
            session["updated_at"] = time.time()
            self.store.set(conversation_id, session, ttl_seconds=VisionConfig.SESSION_TTL_SECONDS)
        except Exception as e:
            logger.warning(f"Failed to record turn for conversation '{conversation_id}': {e}")

    def cleanup_expired(self) -> int:
        """Purge expired sessions and clean up orphan uploaded image files older than TTL."""
        expired_count = self.store.cleanup_expired()

        # Disk files cleanup
        try:
            upload_dir = VisionConfig.UPLOAD_DIR
            if upload_dir.exists():
                now = time.time()
                for f in upload_dir.iterdir():
                    if f.is_file():
                        age = now - f.stat().st_mtime
                        if age > VisionConfig.SESSION_TTL_SECONDS:
                            try:
                                f.unlink()
                            except Exception:
                                pass
        except Exception as e:
            logger.warning(f"Error during disk image cleanup: {e}")

        return expired_count
