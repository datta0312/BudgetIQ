"""Memory-budget and correctness regressions independent of Groq availability."""
import io
import os
import unittest
from unittest.mock import patch, MagicMock


class TestOnnxSafety(unittest.TestCase):
    def test_cache_byte_budget_and_copy_isolation(self):
        from caching.cache_backend import InMemoryTTLCacheBackend
        with patch.dict(os.environ, {"CACHE_MAX_MEMORY_BYTES": "1024"}):
            cache = InMemoryTTLCacheBackend()
        self.assertTrue(cache.set("one", {"text": "x" * 700}, 60))
        self.assertTrue(cache.set("two", {"text": "y" * 700}, 60))
        self.assertIsNone(cache.get("one"))
        self.assertFalse(cache.set("oversize", {"text": "z" * 2000}, 60))
        result = cache.get("two")
        result["text"] = "changed"
        self.assertEqual(cache.get("two")["text"], "y" * 700)

    def test_missing_session_token_and_unknown_image_are_rejected(self):
        from vision.session_store import ImageSessionManager
        from caching.config import CacheConfig
        with patch.object(CacheConfig, "REDIS_URL", ""):
            manager = ImageSessionManager()
        manager.get_or_create_session("owned", "secret")
        with self.assertRaises(PermissionError):
            manager.get_or_create_session("owned", None)
        with self.assertRaises(PermissionError):
            manager.get_image_context("owned", session_token=None)
        self.assertFalse(manager.verify_image_ownership("unknown", "secret"))

    def test_dimensions_are_checked_without_resizing_original(self):
        from PIL import Image
        from vision.image_processor import validate_image_bytes
        data = io.BytesIO()
        Image.new("RGB", (2049, 32)).save(data, format="PNG")
        valid, reason, _ = validate_image_bytes(data.getvalue(), "x.png", "image/png")
        self.assertFalse(valid)
        self.assertIn("dimensions", reason)

    def test_reranking_inference_error_is_not_success(self):
        from reranking.reranker import CrossEncoderReranker
        model = MagicMock()
        model.predict.side_effect = RuntimeError("broken model")
        with patch.object(CrossEncoderReranker, "_model", model):
            with self.assertRaisesRegex(RuntimeError, "Required Cross-Encoder inference failed"):
                CrossEncoderReranker().rerank("budget", [{"text": "budget"}])

    def test_oversize_body_rejected_before_parsing(self):
        from fastapi.testclient import TestClient
        from main import app
        with TestClient(app) as client:
            result = client.post("/chat", content=b"{}", headers={"content-length": "999999999"})
        self.assertEqual(result.status_code, 413)

    def test_quantized_variant_requires_acceptance(self):
        from local_onnx import _session, release_session
        release_session()
        with patch.dict(os.environ, {"ONNX_VARIANT": "int8"}):
            with self.assertRaisesRegex(RuntimeError, "has not passed"):
                _session("embedding")

    def test_inference_backend_resolution_prefers_validated_onnx(self):
        from local_onnx import resolve_inference_backend, is_onnx_backend
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("INFERENCE_BACKEND", None)
            self.assertEqual(resolve_inference_backend(), "onnx")
            self.assertTrue(is_onnx_backend())
        with patch.dict(os.environ, {"INFERENCE_BACKEND": "torch"}):
            self.assertEqual(resolve_inference_backend(), "torch")
            self.assertFalse(is_onnx_backend())
        with patch.dict(os.environ, {"INFERENCE_BACKEND": "onnx"}):
            self.assertEqual(resolve_inference_backend(), "onnx")
            self.assertTrue(is_onnx_backend())
