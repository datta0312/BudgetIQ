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

    def test_missing_onnx_files_fail_clearly_without_pytorch_fallback(self):
        import tempfile
        from pathlib import Path
        import local_onnx
        from services.vector_service import VectorService
        from reranking.reranker import CrossEncoderReranker

        local_onnx.release_session()
        with tempfile.TemporaryDirectory() as missing_root_str:
            missing_root = Path(missing_root_str)
            with patch.dict(os.environ, {}, clear=False):
                os.environ.pop("INFERENCE_BACKEND", None)
                with patch.object(local_onnx, "ROOT", missing_root):
                    # Without compatibility file -> torch, with compatibility file -> onnx even if models/ missing
                    compat = missing_root / "onnx_compatibility.json"
                    compat.write_text('{"accepted": {"fp32": true}}', encoding="utf-8")
                    self.assertEqual(local_onnx.resolve_inference_backend(), "onnx")

                    vs = VectorService()
                    with self.assertRaisesRegex(RuntimeError, "prepare_onnx_deployment.py"):
                        vs.get_embedding_function()

                    CrossEncoderReranker._model = None
                    CrossEncoderReranker._load_error = None
                    rr = CrossEncoderReranker()
                    with self.assertRaisesRegex(RuntimeError, "prepare_onnx_deployment.py"):
                        rr.rerank("budget", [{"text": "budget"}])
                    CrossEncoderReranker._load_error = None

    def test_huggingface_runtime_download_blocked_when_disabled(self):
        import tempfile
        from pathlib import Path
        from services.vector_service import VectorService
        from reranking.reranker import CrossEncoderReranker

        with tempfile.TemporaryDirectory() as empty_dir:
            with patch.dict(os.environ, {"INFERENCE_BACKEND": "torch", "ALLOW_HF_RUNTIME_DOWNLOAD": "false"}):
                vs = VectorService()
                with patch.object(Path, "exists", return_value=False):
                    with self.assertRaisesRegex(RuntimeError, "Hugging Face download blocked"):
                        vs.get_embedding_function()

                CrossEncoderReranker._model = None
                CrossEncoderReranker._load_error = None
                rr = CrossEncoderReranker()
                with patch.object(Path, "exists", return_value=False):
                    with self.assertRaisesRegex(RuntimeError, "Hugging Face download blocked"):
                        rr.rerank("budget", [{"text": "budget"}])
                CrossEncoderReranker._load_error = None

    def test_isolated_job_releases_parent_chroma_and_models_before_spawn(self):
        import isolated_jobs
        from services.vector_service import VectorService
        from reranking.reranker import CrossEncoderReranker

        vs = VectorService.get_instance()
        vs._client = MagicMock()
        vs._collection = MagicMock()
        vs._embedding_function = MagicMock()
        CrossEncoderReranker._model = MagicMock()

        def verify_released(*args, **kwargs):
            self.assertIsNone(vs._client)
            self.assertIsNone(vs._collection)
            self.assertIsNone(vs._embedding_function)
            self.assertIsNone(CrossEncoderReranker._model)
            res = MagicMock()
            res.returncode = 0
            # Write minimal valid response JSON to request's sibling response file
            response_path = Path(args[0][3])
            response_path.write_text('{"result": {"status": "ok"}}', encoding="utf-8")
            return res

        from pathlib import Path
        with patch("isolated_jobs.subprocess.run", side_effect=verify_released):
            out = isolated_jobs.run("evaluation.evaluation_runner", "run_evaluation_job", {"payload": {}})
        self.assertEqual(out, {"status": "ok"})
