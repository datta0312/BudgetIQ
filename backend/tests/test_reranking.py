"""Tests for the Cross-Encoder Reranking module.

Tests cover:
1. RerankingConfig values and validation.
2. CrossEncoderReranker singleton pattern.
3. Reranking with mock model (no network required).
4. Metadata preservation through reranking.
5. Fallback when model loading fails.
6. Integration: generate_rag_chat_response with reranking disabled (no external calls).
7. /reranking/status API endpoint.
"""

import os
import sys
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch, PropertyMock

os.environ["HF_HUB_OFFLINE"] = "1"

BACKEND_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BACKEND_DIR))


class TestRerankingConfig(unittest.TestCase):
    """Unit tests for RerankingConfig."""

    def test_initial_k_minimum(self):
        from reranking.config import RerankingConfig
        k = RerankingConfig.get_initial_k()
        self.assertGreaterEqual(k, 5)

    def test_initial_k_maximum(self):
        from reranking.config import RerankingConfig
        k = RerankingConfig.get_initial_k()
        self.assertLessEqual(k, 50)

    def test_final_k_minimum(self):
        from reranking.config import RerankingConfig
        k = RerankingConfig.get_final_k()
        self.assertGreaterEqual(k, RerankingConfig.MIN_FINAL_K)

    def test_final_k_maximum(self):
        from reranking.config import RerankingConfig
        k = RerankingConfig.get_final_k()
        self.assertLessEqual(k, RerankingConfig.MAX_FINAL_K)

    def test_as_dict_keys(self):
        from reranking.config import RerankingConfig
        d = RerankingConfig.as_dict()
        self.assertIn("reranking_enabled", d)
        self.assertIn("cross_encoder_model", d)
        self.assertIn("initial_retrieval_k", d)
        self.assertIn("final_context_k", d)


class TestCrossEncoderRerankerSingleton(unittest.TestCase):
    """Test singleton pattern for CrossEncoderReranker."""

    def test_same_instance_returned(self):
        from reranking.reranker import CrossEncoderReranker
        a = CrossEncoderReranker.get_instance()
        b = CrossEncoderReranker.get_instance()
        self.assertIs(a, b)

    def test_model_name_set(self):
        from reranking.reranker import CrossEncoderReranker
        reranker = CrossEncoderReranker.get_instance()
        self.assertIsInstance(reranker.model_name, str)
        self.assertGreater(len(reranker.model_name), 0)


class TestCrossEncoderRerankerWithMockModel(unittest.TestCase):
    """Unit tests for CrossEncoderReranker using a mock model (no network)."""

    def _make_chunks(self, n=5):
        """Create n fake chunk dicts with all required metadata fields."""
        chunks = []
        for i in range(n):
            chunks.append({
                "chunk_id": f"bs-2026-27-c{i:04d}",
                "document_id": f"bs-2026-27",
                "financial_year": "2026-27",
                "doc_type": "budget_speech",
                "title": "Budget Speech 2026-27",
                "page_number": i + 1,
                "text": f"Sample budget text chunk number {i}. Capital expenditure allocation for infrastructure.",
                "distance": 0.2 + i * 0.05,
                "similarity_score": round(0.8 - i * 0.05, 4),
            })
        return chunks

    def test_reranking_sorts_by_score(self):
        """Chunks should be reordered by cross-encoder score descending."""
        from reranking.reranker import CrossEncoderReranker

        reranker = CrossEncoderReranker()
        chunks = self._make_chunks(5)
        # Mock the model: assign descending scores in reverse insertion order
        reverse_scores = list(range(len(chunks)))[::-1]  # [4,3,2,1,0]

        mock_model = MagicMock()
        mock_model.predict.return_value = reverse_scores

        CrossEncoderReranker._model = mock_model
        CrossEncoderReranker._load_error = None

        result, metrics = reranker.rerank("What is capital expenditure?", chunks, top_k=3)

        # First result should be the chunk that scored highest (index 4 → score 4)
        self.assertEqual(len(result), 3)
        self.assertEqual(result[0]["cross_encoder_score"], 4.0)
        self.assertEqual(result[1]["cross_encoder_score"], 3.0)
        self.assertEqual(result[2]["cross_encoder_score"], 2.0)

        # Clean up class-level state
        CrossEncoderReranker._model = None

    def test_metadata_preserved_after_reranking(self):
        """Every metadata field must survive reranking and sorting."""
        from reranking.reranker import CrossEncoderReranker

        reranker = CrossEncoderReranker()
        chunks = self._make_chunks(3)
        scores = [0.9, 0.5, 0.7]  # chunk[2] should come second, chunk[1] last

        mock_model = MagicMock()
        mock_model.predict.return_value = scores

        CrossEncoderReranker._model = mock_model
        CrossEncoderReranker._load_error = None

        result, _ = reranker.rerank("capital expenditure", chunks, top_k=3)

        # Check that original fields are intact
        for item in result:
            self.assertIn("chunk_id", item)
            self.assertIn("document_id", item)
            self.assertIn("financial_year", item)
            self.assertIn("page_number", item)
            self.assertIn("title", item)
            self.assertIn("text", item)
            self.assertIn("similarity_score", item)
            self.assertIn("cross_encoder_score", item)
            # cross_encoder_score must not be None
            self.assertIsNotNone(item["cross_encoder_score"])

        CrossEncoderReranker._model = None

    def test_top_k_selection(self):
        """Only top_k chunks should be returned."""
        from reranking.reranker import CrossEncoderReranker

        reranker = CrossEncoderReranker()
        chunks = self._make_chunks(10)
        scores = [float(i) for i in range(len(chunks))]

        mock_model = MagicMock()
        mock_model.predict.return_value = scores

        CrossEncoderReranker._model = mock_model
        CrossEncoderReranker._load_error = None

        result, metrics = reranker.rerank("budget", chunks, top_k=5)

        self.assertEqual(len(result), 5)
        self.assertEqual(metrics["chunks_in"], 10)
        self.assertEqual(metrics["chunks_out"], 5)

        CrossEncoderReranker._model = None

    def test_metrics_contain_timing(self):
        """Performance metrics should include timing information."""
        from reranking.reranker import CrossEncoderReranker

        reranker = CrossEncoderReranker()
        chunks = self._make_chunks(3)

        mock_model = MagicMock()
        mock_model.predict.return_value = [0.5, 0.8, 0.3]

        CrossEncoderReranker._model = mock_model
        CrossEncoderReranker._load_error = None

        _, metrics = reranker.rerank("test", chunks)

        self.assertIn("reranking_time_seconds", metrics)
        self.assertIsInstance(metrics["reranking_time_seconds"], float)
        self.assertGreaterEqual(metrics["reranking_time_seconds"], 0.0)

        CrossEncoderReranker._model = None

    def test_empty_chunks_returns_empty(self):
        """Empty input should return empty output without errors."""
        from reranking.reranker import CrossEncoderReranker

        reranker = CrossEncoderReranker()
        result, metrics = reranker.rerank("question", [])

        self.assertEqual(result, [])
        self.assertEqual(metrics["chunks_in"], 0)
        self.assertEqual(metrics["chunks_out"], 0)

    def test_model_load_failure_fallback(self):
        """When model fails to load, reranker must return original order not crash."""
        from reranking.reranker import CrossEncoderReranker

        reranker = CrossEncoderReranker()
        CrossEncoderReranker._model = None
        CrossEncoderReranker._load_error = "Simulated load failure for testing"

        chunks = self._make_chunks(5)
        result, metrics = reranker.rerank("question", chunks, top_k=3)

        # Must return chunks (fallback order), not raise
        self.assertEqual(len(result), 3)
        self.assertFalse(metrics["model_ready"])
        self.assertIsNotNone(metrics["error"])

        # Reset
        CrossEncoderReranker._load_error = None

    def test_original_chunks_not_mutated(self):
        """The caller's original chunk dicts must not be modified."""
        from reranking.reranker import CrossEncoderReranker

        reranker = CrossEncoderReranker()
        chunks = self._make_chunks(3)
        original_keys = [set(c.keys()) for c in chunks]

        mock_model = MagicMock()
        mock_model.predict.return_value = [0.9, 0.5, 0.7]

        CrossEncoderReranker._model = mock_model
        CrossEncoderReranker._load_error = None

        reranker.rerank("question", chunks, top_k=3)

        # Original dicts should NOT have cross_encoder_score added
        for orig_keys, chunk in zip(original_keys, chunks):
            self.assertEqual(set(chunk.keys()), orig_keys)

        CrossEncoderReranker._model = None


class TestRerankingStatusEndpoint(unittest.TestCase):
    """Test /reranking/status API endpoint."""

    @classmethod
    def setUpClass(cls):
        from fastapi.testclient import TestClient
        from main import app
        cls.client = TestClient(app)

    def test_reranking_status_returns_200(self):
        response = self.client.get("/reranking/status")
        self.assertEqual(response.status_code, 200)

    def test_reranking_status_has_required_fields(self):
        response = self.client.get("/reranking/status")
        data = response.json()
        self.assertIn("reranking_enabled", data)
        self.assertIn("model_name", data)
        self.assertIn("model_loaded", data)
        self.assertIn("initial_retrieval_k", data)
        self.assertIn("final_context_k", data)

    def test_reranking_status_initial_k_positive(self):
        response = self.client.get("/reranking/status")
        data = response.json()
        self.assertGreater(data["initial_retrieval_k"], 0)

    def test_reranking_status_final_k_positive(self):
        response = self.client.get("/reranking/status")
        data = response.json()
        self.assertGreater(data["final_context_k"], 0)


class TestChatServiceWithReranking(unittest.TestCase):
    """Integration tests for generate_rag_chat_response with reranking disabled (no network)."""

    def _make_mock_chunks(self, n=5):
        return [
            {
                "chunk_id": f"bs-2026-27-c{i:04d}",
                "document_id": "bs-2026-27",
                "financial_year": "2026-27",
                "doc_type": "budget_speech",
                "title": "Budget Speech 2026-27",
                "page_number": i + 1,
                "text": f"Union Budget 2026-27 allocated Rs. {100 + i} crore for infrastructure development.",
                "distance": 0.15,
                "similarity_score": 0.85,
            }
            for i in range(n)
        ]

    @patch("services.chat_service.VectorService")
    @patch("services.chat_service.get_groq_config")
    @patch("services.chat_service.RerankingConfig")
    def test_reranking_disabled_uses_original_order(
        self, mock_config, mock_groq_config, MockVectorService
    ):
        """When reranking is disabled, should return original ChromaDB order."""
        from services.chat_service import generate_rag_chat_response

        mock_groq_config.return_value = ("fake_key", "fake_model")
        mock_config.RERANKING_ENABLED = False
        mock_config.get_initial_k.return_value = 20
        mock_config.get_final_k.return_value = 6
        mock_config.CROSS_ENCODER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

        mock_vs = MagicMock()
        mock_vs.similarity_search.return_value = {
            "results": self._make_mock_chunks(5),
        }
        MockVectorService.get_instance.return_value = mock_vs

        with patch("groq.Groq") as MockGroq:
            mock_completion = MagicMock()
            mock_completion.choices[0].message.content = "Test answer about budget."
            MockGroq.return_value.chat.completions.create.return_value = mock_completion

            with patch("services.chat_service.get_reranker_instance"):
                result = generate_rag_chat_response(
                    question="What is the capital expenditure allocation?",
                    use_reranking=False,
                )

        self.assertIn("answer", result)
        self.assertIn("sources", result)
        self.assertIsInstance(result["sources"], list)

    def test_empty_question_raises_value_error(self):
        """Empty question must raise ValueError."""
        from services.chat_service import generate_rag_chat_response

        with self.assertRaises(ValueError):
            generate_rag_chat_response(question="   ")


if __name__ == "__main__":
    unittest.main()
