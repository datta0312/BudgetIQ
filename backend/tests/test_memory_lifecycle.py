"""Regression tests for model lifecycle and image memory retention."""
import asyncio
import subprocess
import sys
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import MagicMock, patch


class TestMemoryLifecycle(unittest.TestCase):
    def test_fresh_startup_and_health_do_not_import_heavy_dependencies(self):
        code = """
import asyncio, sys
import main
asyncio.run(main.validate_persistent_storage())
health = asyncio.run(main.get_health())
assert health['vector_store_status'] == 'not_loaded', health
assert health['storage_validated'] is False
for name in ('torch', 'sentence_transformers', 'chromadb', 'ragas', 'datasets', 'numpy', 'pymupdf', 'PIL.Image', 'evaluation.evaluation_runner'):
    assert name not in sys.modules, name
"""
        result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=45)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_concurrent_client_initialization_is_singleton(self):
        from services.vector_service import VectorService
        with tempfile.TemporaryDirectory() as directory:
            service = VectorService(persist_dir=Path(directory))
            with patch("chromadb.PersistentClient") as factory:
                with ThreadPoolExecutor(max_workers=4) as pool:
                    clients = list(pool.map(lambda _: service.get_client(), range(8)))
                factory.assert_called_once()
                self.assertTrue(all(c is clients[0] for c in clients))

    def test_stats_do_not_initialize_embeddings(self):
        from services.vector_service import VectorService
        service = VectorService()
        service._client = MagicMock()
        collection = service._client.get_collection.return_value
        collection.count.return_value = 2
        collection.get.return_value = {"metadatas": [{"document_id": "a"}, {"document_id": "b"}]}
        with patch.object(service, "get_embedding_function", side_effect=AssertionError("Model loaded")):
            self.assertEqual(service.get_stats()["total_records"], 2)
        service._client.get_collection.assert_called_once_with(name=service.collection_name, embedding_function=None)

    def test_sessions_keep_image_metadata_not_base64(self):
        from vision.session_store import ImageSessionManager
        from caching.config import CacheConfig
        with patch.object(CacheConfig, "REDIS_URL", ""):
            manager = ImageSessionManager()
        manager.register_image("memory-test", "img-test", "x.png", "image/png", 1024,
                               "hash", "data:image/png;base64," + "a" * 100000,
                               "/unused/test.png", "table", "token")
        saved = manager.store.get("memory-test")
        self.assertNotIn("data_url", saved["images"]["img-test"])
        self.assertEqual(saved["images"]["img-test"]["file_path"], "/unused/test.png")

    def test_evaluation_never_allocates_fallback_model(self):
        from evaluation.evaluation_metrics import EvaluationMetricsCalculator
        with patch("services.vector_service.VectorService.get_instance", side_effect=RuntimeError("no RAM")):
            with self.assertRaisesRegex(RuntimeError, "no RAM"):
                EvaluationMetricsCalculator().get_embedding_function()

    def test_busy_backend_rejects_upload_before_parsing_but_serves_health(self):
        import main
        from fastapi.testclient import TestClient
        gate = asyncio.Lock()
        asyncio.run(gate.acquire())
        try:
            with patch.object(main, "_work_gate", gate), TestClient(main.app) as client:
                response = client.post("/chat/upload-image", content=b"not a multipart image")
                self.assertEqual(response.status_code, 503)
                self.assertEqual(response.headers["Retry-After"], "2")
                self.assertEqual(client.get("/health").status_code, 200)
        finally:
            gate.release()

    def test_vision_reads_only_selected_image_from_disk(self):
        from vision.vision_service import VisionService
        from vision.image_processor import format_data_url
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "selected.png"
            path.write_bytes(b"selected-image-bytes")
            client = MagicMock()
            client.chat.completions.create.return_value.choices[0].message.content = "Answer"
            with patch("vision.vision_service.get_groq_vision_client", return_value=client):
                answer = VisionService().answer_multiturn_query("Explain", {
                    "file_path": str(path), "mime_type": "image/png", "structured_analysis": "table",
                })
            self.assertEqual(answer, "Answer")
            messages = client.chat.completions.create.call_args.kwargs["messages"]
            self.assertEqual(messages[-1]["content"][1]["image_url"]["url"], format_data_url(b"selected-image-bytes"))

    def test_reranker_oom_is_not_silent_fallback(self):
        from reranking.reranker import CrossEncoderReranker
        model = MagicMock()
        model.predict.side_effect = RuntimeError("out of memory")
        with patch.object(CrossEncoderReranker, "_model", model):
            with self.assertRaisesRegex(RuntimeError, "Increase backend RAM"):
                CrossEncoderReranker().rerank("budget", [{"text": "budget"}])


if __name__ == "__main__":
    unittest.main()
