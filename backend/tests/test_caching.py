"""Comprehensive tests for BudgetIQ Response Caching.

Covers:
1. Cache key generation determinism, normalization, and isolation.
2. Question and financial-year filter segregation (no cross-year contamination).
3. In-memory TTL backend: get, set, delete, clear, and TTL expiration.
4. ResponseCache coordinator: hit vs miss flow, metrics tracking.
5. Caching filters: skip insufficient-information, errors, and mock responses.
6. Integration with chat_service: cache miss on first query, cache hit on repeat query.
7. Metadata preservation on cache hit (source title, financial year, page number, similarity, cross_encoder_score).
8. Cache bypass when use_cache=False or CACHE_ENABLED=false.
9. Evaluation runner explicitly bypasses response caching.
10. Redis fallback when Redis connection fails.
11. API endpoints: /cache/status and /cache/clear.
"""

import time
import unittest
from unittest.mock import patch, MagicMock

from caching.config import CacheConfig
from caching.cache_backend import InMemoryTTLCacheBackend, RedisCacheBackend
from caching.cache_service import (
    ResponseCache,
    generate_cache_key,
    normalize_question,
    get_cache_instance,
)
from schemas import ChatResponse, CacheMetricsResponse


class TestCacheKeyGeneration(unittest.TestCase):
    """Test deterministic key generation and isolation."""

    def test_normalization_whitespace_and_case(self):
        k1 = generate_cache_key("What is the Budget?", "2026-27")
        k2 = generate_cache_key("  what   is the budget?  ", "2026-27")
        k3 = generate_cache_key("what is the budget", "2026-27")
        self.assertEqual(k1, k2)
        self.assertEqual(k1, k3)

    def test_different_questions_produce_different_keys(self):
        k1 = generate_cache_key("What is capital expenditure?", "2026-27")
        k2 = generate_cache_key("What is fiscal deficit?", "2026-27")
        self.assertNotEqual(k1, k2)

    def test_different_financial_years_produce_different_keys(self):
        q = "What is the education allocation?"
        k_2025 = generate_cache_key(q, "2025-26")
        k_2026 = generate_cache_key(q, "2026-27")
        k_all = generate_cache_key(q, None)
        self.assertNotEqual(k_2025, k_2026)
        self.assertNotEqual(k_2025, k_all)
        self.assertNotEqual(k_2026, k_all)

    def test_different_top_k_produce_different_keys(self):
        k_k3 = generate_cache_key("Tax slabs?", "2026-27", top_k=3)
        k_k5 = generate_cache_key("Tax slabs?", "2026-27", top_k=5)
        self.assertNotEqual(k_k3, k_k5)

    def test_reranking_settings_affect_keys(self):
        k_rr_on = generate_cache_key("Tax slabs?", "2026-27", use_reranking=True)
        k_rr_off = generate_cache_key("Tax slabs?", "2026-27", use_reranking=False)
        self.assertNotEqual(k_rr_on, k_rr_off)

    def test_model_version_affects_keys(self):
        k_m1 = generate_cache_key("Tax slabs?", "2026-27", model_name="qwen/qwen3.8-27b")
        k_m2 = generate_cache_key("Tax slabs?", "2026-27", model_name="llama3-70b-8192")
        self.assertNotEqual(k_m1, k_m2)


class TestInMemoryTTLCacheBackend(unittest.TestCase):
    """Test in-memory TTL backend operations."""

    def setUp(self):
        self.backend = InMemoryTTLCacheBackend(max_items=5)

    def test_set_and_get(self):
        data = {"answer": "Sample answer", "sources": [{"doc": "Doc1", "page": "Page 1"}]}
        self.backend.set("key1", data, ttl_seconds=60)
        retrieved = self.backend.get("key1")
        self.assertIsNotNone(retrieved)
        self.assertEqual(retrieved["answer"], "Sample answer")
        self.assertEqual(len(retrieved["sources"]), 1)

    def test_miss_returns_none(self):
        self.assertIsNone(self.backend.get("nonexistent_key"))

    def test_ttl_expiration(self):
        data = {"answer": "Short-lived answer"}
        # Store with 1 second TTL
        self.backend.set("expiring_key", data, ttl_seconds=1)
        self.assertIsNotNone(self.backend.get("expiring_key"))
        time.sleep(1.1)
        self.assertIsNone(self.backend.get("expiring_key"))

    def test_delete_and_clear(self):
        self.backend.set("k1", {"val": 1}, ttl_seconds=60)
        self.backend.set("k2", {"val": 2}, ttl_seconds=60)
        self.assertEqual(self.backend.count(), 2)

        self.backend.delete("k1")
        self.assertIsNone(self.backend.get("k1"))
        self.assertIsNotNone(self.backend.get("k2"))

        self.backend.clear()
        self.assertEqual(self.backend.count(), 0)

    def test_capacity_eviction(self):
        # max_items is 5
        for i in range(6):
            self.backend.set(f"key_{i}", {"index": i}, ttl_seconds=60)
        self.assertLessEqual(self.backend.count(), 5)


class TestResponseCacheCoordinator(unittest.TestCase):
    """Test ResponseCache business logic and filters."""

    def setUp(self):
        ResponseCache.reset_instance()
        self.cache = ResponseCache()
        self.cache.clear()

    def tearDown(self):
        ResponseCache.reset_instance()

    def test_caching_valid_response(self):
        resp = {
            "question": "What is Capex?",
            "answer": "Capital expenditure creates long-term physical assets.",
            "sources": [
                {
                    "doc": "Budget Speech 2026-27",
                    "year": "2026-27",
                    "page": "Page 12",
                    "similarity_score": 0.85,
                    "cross_encoder_score": 2.45,
                }
            ],
            "mode": "rag",
            "financial_year": "2026-27",
        }
        key = "test_valid_key"
        self.assertTrue(self.cache.should_cache_response(resp))
        saved = self.cache.set_response(key, resp, ttl_seconds=60)
        self.assertTrue(saved)

        # Check retrieval and metrics
        hit_data = self.cache.get_response(key)
        self.assertIsNotNone(hit_data)
        self.assertTrue(hit_data["cached"])
        self.assertEqual(hit_data["answer"], resp["answer"])

        metrics = self.cache.get_metrics()
        self.assertEqual(metrics["hits"], 1)
        self.assertEqual(metrics["misses"], 0)
        self.assertEqual(metrics["writes"], 1)
        self.assertEqual(metrics["hit_rate_percentage"], 100.0)

    def test_cache_miss_increments_metric(self):
        result = self.cache.get_response("unknown_key_xyz")
        self.assertIsNone(result)
        metrics = self.cache.get_metrics()
        self.assertEqual(metrics["misses"], 1)
        self.assertEqual(metrics["hits"], 0)

    def test_no_source_answers_are_skipped_but_grounded_uncertainty_has_short_ttl(self):
        # Empty sources are not cached. Real source-backed caveats use 30s TTL.
        resp_no_sources = {
            "question": "Historical budget from 1950?",
            "answer": "No relevant data found.",
            "sources": [],
            "mode": "rag",
        }
        self.assertFalse(self.cache.should_cache_response(resp_no_sources))

        resp_insufficient = {
            "question": "Historical budget from 1950?",
            "answer": "The available official Union Budget documents do not contain enough information to answer your question.",
            "sources": [{"doc": "Budget Speech"}],
            "mode": "rag",
        }
        self.assertTrue(self.cache.should_cache_response(resp_insufficient))
        with patch.object(self.cache.active_backend, "set", return_value=True) as store:
            self.assertTrue(self.cache.set_response("uncertain", resp_insufficient))
            self.assertEqual(store.call_args.kwargs["ttl_seconds"], 30)

    def test_does_not_cache_mock_or_error(self):
        mock_resp = {
            "question": "Sample?",
            "answer": "Sample mock answer",
            "sources": [{"doc": "Mock Doc"}],
            "mode": "mock",
        }
        self.assertFalse(self.cache.should_cache_response(mock_resp))

        err_resp = {
            "question": "Sample?",
            "answer": "",
            "sources": [],
            "mode": "rag",
            "is_error": True,
        }
        self.assertFalse(self.cache.should_cache_response(err_resp))


class TestChatServiceCachingIntegration(unittest.TestCase):
    """Integration tests with services.chat_service."""

    def setUp(self):
        ResponseCache.reset_instance()
        self.cache = ResponseCache.get_instance()
        self.cache.clear()

    @patch("services.chat_service.get_groq_config")
    @patch("services.vector_service.VectorService.similarity_search")
    @patch("groq.Groq")
    def test_cache_miss_then_cache_hit(self, mock_groq_class, mock_sim_search, mock_groq_config):
        mock_groq_config.return_value = ("test_key", "qwen/qwen3.8-27b")

        # Mock vector search
        mock_sim_search.return_value = {
            "results": [
                {
                    "chunk_id": "bs-2026-27-c0001",
                    "document_id": "bs-2026-27",
                    "title": "Union Budget Speech 2026-27",
                    "financial_year": "2026-27",
                    "page_number": 4,
                    "text": "The allocation for rural infrastructure is Rs 50,000 crore.",
                    "similarity_score": 0.91,
                }
            ]
        }

        # Mock Groq client
        mock_client = MagicMock()
        mock_choice = MagicMock()
        mock_choice.message.content = "Rural infrastructure received an allocation of Rs 50,000 crore."
        mock_completion = MagicMock(choices=[mock_choice])
        mock_client.chat.completions.create.return_value = mock_completion
        mock_groq_class.return_value = mock_client

        from services.chat_service import generate_rag_chat_response

        # Request 1: Fresh call -> Cache Miss -> Generates and writes to cache
        resp1 = generate_rag_chat_response(
            question="What is the allocation for rural infrastructure in 2026-27?",
            financial_year="2026-27",
            use_reranking=False,
            use_cache=True,
        )
        self.assertFalse(resp1.get("cache_hit"))
        self.assertFalse(resp1.get("cached"))
        self.assertEqual(mock_groq_class.return_value.chat.completions.create.call_count, 1)
        self.assertEqual(len(resp1["sources"]), 1)
        self.assertEqual(resp1["sources"][0]["doc"], "Union Budget Speech 2026-27")
        self.assertEqual(resp1["sources"][0]["page_number"], 4)

        # Request 2: Identical call -> Cache Hit -> Returns cached response without calling Groq!
        resp2 = generate_rag_chat_response(
            question="What is the allocation for rural infrastructure in 2026-27?",
            financial_year="2026-27",
            use_reranking=False,
            use_cache=True,
        )
        self.assertTrue(resp2.get("cache_hit"))
        self.assertTrue(resp2.get("cached"))
        # Groq call count must remain 1!
        self.assertEqual(mock_groq_class.return_value.chat.completions.create.call_count, 1)

        # Content and sources must be identically preserved
        self.assertEqual(resp1["answer"], resp2["answer"])
        self.assertEqual(len(resp2["sources"]), 1)
        self.assertEqual(resp2["sources"][0]["doc"], "Union Budget Speech 2026-27")
        self.assertEqual(resp2["sources"][0]["page_number"], 4)

    @patch("services.chat_service.get_groq_config")
    @patch("services.vector_service.VectorService.similarity_search")
    @patch("groq.Groq")
    def test_cache_bypass_flag(self, mock_groq_class, mock_sim_search, mock_groq_config):
        mock_groq_config.return_value = ("test_key", "qwen/qwen3.8-27b")
        mock_sim_search.return_value = {
            "results": [
                {
                    "chunk_id": "bs-2026-27-c0002",
                    "title": "Union Budget Speech 2026-27",
                    "financial_year": "2026-27",
                    "page_number": 6,
                    "text": "Health sector allocation text.",
                    "similarity_score": 0.88,
                }
            ]
        }
        mock_client = MagicMock()
        mock_choice = MagicMock()
        mock_choice.message.content = "Health sector received substantial funding."
        mock_client.chat.completions.create.return_value = MagicMock(choices=[mock_choice])
        mock_groq_class.return_value = mock_client

        from services.chat_service import generate_rag_chat_response

        # Request with use_cache=False
        resp = generate_rag_chat_response(
            question="Health allocation?",
            financial_year="2026-27",
            use_reranking=False,
            use_cache=False,
        )
        self.assertFalse(resp.get("cache_hit"))
        self.assertFalse(resp.get("cached"))

        # Verify nothing was added to cache
        metrics = self.cache.get_metrics()
        self.assertEqual(metrics["writes"], 0)


class TestRedisFallback(unittest.TestCase):
    """Test graceful handling when Redis is unavailable."""

    def test_redis_init_fails_gracefully(self):
        # Point to invalid port
        backend = RedisCacheBackend(redis_url="redis://127.0.0.1:9999/0", socket_timeout=0.1)
        self.assertFalse(backend.is_healthy())
        # Operations return None or False without raising exceptions
        self.assertIsNone(backend.get("dummy_key"))
        self.assertFalse(backend.set("dummy_key", {"val": 1}, 10))
        self.assertFalse(backend.delete("dummy_key"))
        self.assertFalse(backend.clear())
        self.assertEqual(backend.count(), 0)


class TestEvaluationBypassesCache(unittest.TestCase):
    """Ensure AI evaluation runner explicitly bypasses caching."""

    def test_evaluation_run_options_cache_default_false(self):
        from evaluation.evaluation_runner import EvaluationRunOptions
        opts = EvaluationRunOptions()
        self.assertFalse(opts.use_cache)


class TestCacheApiEndpoints(unittest.TestCase):
    """Test FastAPI /cache/status and /cache/clear endpoints."""

    def setUp(self):
        from fastapi.testclient import TestClient
        from main import app
        self.client = TestClient(app)

    def test_cache_status_endpoint(self):
        response = self.client.get("/cache/status")
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertIn("cache_enabled", data)
        self.assertIn("backend_type", data)
        self.assertIn("hits", data)
        self.assertIn("misses", data)
        self.assertIn("hit_rate_percentage", data)
        self.assertIn("writes", data)
        self.assertIn("errors", data)
        self.assertIn("default_ttl_seconds", data)
        # Ensure answer contents are NOT exposed in monitoring endpoint
        self.assertNotIn("answer", data)
        self.assertNotIn("cached_responses", data)

    def test_cache_clear_endpoint(self):
        response = self.client.post("/cache/clear")
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertTrue(data.get("success"))
        self.assertIn("cleared successfully", data.get("message", "").lower())


if __name__ == "__main__":
    unittest.main()
