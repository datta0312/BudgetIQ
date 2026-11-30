"""Fault-injection tests only; live performance audits never mock Groq."""
import json
import os
import threading
import time
import unittest
from unittest.mock import patch, MagicMock

import httpx
from groq import Groq, AuthenticationError
import groq_transport as transport


def success():
    return httpx.Response(200, json={"id": "test", "object": "chat.completion", "created": 0,
        "model": "test-model", "choices": [{"index": 0, "finish_reason": "stop",
        "message": {"role": "assistant", "content": "test response"}}]})


class TestGroqTransport(unittest.TestCase):
    def setUp(self):
        transport._cooldowns.clear()
        self.calls = []

    def client(self, handler):
        def send(request):
            self.calls.append(request)
            return handler(request)
        client = Groq(api_key="unit-test-key", max_retries=0,
                      http_client=httpx.Client(transport=httpx.MockTransport(send)))
        self.addCleanup(client.close)
        return client

    def call(self, client):
        return transport.complete(client, model="test-model", messages=[{"role": "user", "content": "test"}])

    def test_long_retry_after_fails_fast_and_cooldown_makes_no_request(self):
        client = self.client(lambda _: httpx.Response(429, headers={"retry-after": "40"},
                            json={"error": {"message": "rate limited"}}))
        started = time.monotonic()
        with self.assertRaises(transport.GroqUnavailable) as raised:
            self.call(client)
        self.assertEqual(raised.exception.status_code, 429)
        self.assertEqual(raised.exception.retry_after, 40)
        self.assertLess(time.monotonic() - started, 1)
        with self.assertRaises(transport.GroqUnavailable):
            self.call(client)
        self.assertEqual(len(self.calls), 1)

    def test_short_retry_after_retries_once_and_logs(self):
        def handler(_):
            return (httpx.Response(429, headers={"retry-after": "0.01"},
                    json={"error": {"message": "rate limited"}}) if len(self.calls) == 1 else success())
        with self.assertLogs("budgetiq.groq", level="INFO") as logs:
            result = self.call(self.client(handler))
        self.assertEqual(result.choices[0].message.content, "test response")
        self.assertEqual(len(self.calls), 2)
        events = [json.loads(line.split("groq_attempt ", 1)[1]) for line in logs.output]
        self.assertEqual([e["status"] for e in events], [429, 200])
        self.assertEqual([e["retry_count"] for e in events], [0, 1])
        self.assertEqual(events[0]["retry_after_seconds"], 0.01)
        self.assertNotIn("unit-test-key", str(logs.output))

    def test_persistent_500_is_bounded(self):
        client = self.client(lambda _: httpx.Response(503, json={"error": {"message": "unavailable"}}))
        with self.assertRaises(transport.GroqUnavailable):
            self.call(client)
        self.assertEqual(len(self.calls), 2)

    def test_auth_error_is_not_retried(self):
        client = self.client(lambda _: httpx.Response(401, json={"error": {"message": "invalid"}}))
        with self.assertRaises(AuthenticationError):
            self.call(client)
        self.assertEqual(len(self.calls), 1)

    def test_stream_is_consumed_once_and_closed(self):
        class Body(httpx.SyncByteStream):
            closed = False
            def __iter__(self):
                yield b'data: {"choices":[{"index":0,"delta":{"content":"answer"}}]}\n\n'
                yield b'data: [DONE]\n\n'
            def close(self):
                self.closed = True
        body = Body()
        client = self.client(lambda _: httpx.Response(200, stream=body,
                            headers={"content-type": "text/event-stream"}))
        from services import chat_service
        vector = MagicMock()
        vector.similarity_search.return_value = {"results": [{"text": "official budget excerpt",
            "financial_year": "2026-27", "page_number": 2, "chunk_id": "test-chunk"}]}
        with patch.object(chat_service, "get_groq_config", return_value=("unit-test-key", "test-model")), \
             patch.object(chat_service, "_get_groq_client", return_value=client), \
             patch.object(chat_service.VectorService, "get_instance", return_value=vector):
            result = chat_service.generate_rag_chat_response("test", financial_year="2026-27",
                                                           use_cache=False, use_reranking=False)
        self.assertEqual(result["answer"], "answer")
        self.assertEqual(result["sources"][0]["page_number"], 2)
        self.assertEqual(vector.similarity_search.call_args.kwargs["financial_year"], "2026-27")
        self.assertTrue(body.closed)
        self.assertEqual(len(self.calls), 1)

    def test_cached_answer_remains_available_during_cooldown(self):
        from services import chat_service
        import main
        from fastapi.testclient import TestClient
        transport._cooldown("unit-test-key", "test-model", 40)
        saved = {"answer": "previous answer", "sources": [{"year": "2026-27", "page": "Page 2"}]}
        with patch.object(chat_service, "try_get_cached_chat_response", return_value=saved), \
             patch.object(main, "generate_rag_chat_response", side_effect=AssertionError("regenerated cache")), \
             TestClient(main.app) as client:
            response = client.post("/chat", json={"question": "cached question"})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), saved)

    def test_retry_after_parser_rejects_nonfinite_values(self):
        for value in ("nan", "inf", "bad date"):
            self.assertIsNone(transport.retry_after_seconds({"retry-after": value}))
        self.assertEqual(transport.retry_after_seconds({"retry-after": "1.5"}), 1.5)

    def test_absolute_deadline_and_no_unbounded_queue(self):
        release = threading.Event()
        def handler(_):
            release.wait(2)
            return success()
        client = self.client(handler)
        try:
            with patch.dict(os.environ, {"GROQ_DEADLINE_SECONDS": "0.1"}):
                started = time.monotonic()
                with self.assertRaisesRegex(transport.GroqUnavailable, "too long"):
                    self.call(client)
                self.assertLess(time.monotonic() - started, 0.5)
                with self.assertRaisesRegex(transport.GroqUnavailable, "another request"):
                    self.call(client)
                self.assertLessEqual(len(self.calls), 1)
        finally:
            release.set()
            # Drain this test's worker before closing its transport.
            transport._pool.submit(lambda: None).result(timeout=2)

    def test_cooldown_skips_retrieval_and_surfaces_retry_after(self):
        from services import chat_service
        import main
        from fastapi.testclient import TestClient
        transport._cooldown("unit-test-key", "test-model", 40)
        with patch.object(chat_service, "get_groq_config", return_value=("unit-test-key", "test-model")), \
             patch.object(chat_service.CacheConfig, "CACHE_ENABLED", False), \
             patch.object(chat_service.VectorService, "get_instance", side_effect=AssertionError("unexpected retrieval")), \
             TestClient(main.app) as client:
            response = client.post("/chat", json={"question": "unique cooldown probe"})
        self.assertEqual(response.status_code, 429)
        self.assertIn("Retry-After", response.headers)
        self.assertIn("temporarily rate-limited", response.json()["detail"])

    def test_child_job_swaps_sessions_without_changing_parent_policy(self):
        import isolated_jobs
        from pathlib import Path
        def child(command, **kwargs):
            self.assertEqual(kwargs["env"]["ONNX_KEEP_BOTH_SESSIONS"], "false")
            Path(command[-1]).write_text('{"result": {"ok": true}}')
            return type("Process", (), {"returncode": 0})()
        with patch.dict(os.environ, {"ONNX_KEEP_BOTH_SESSIONS": "true"}), \
             patch.object(isolated_jobs, "release_parent_resources"), \
             patch.object(isolated_jobs.subprocess, "run", side_effect=child):
            self.assertEqual(isolated_jobs.run("module", "function", {}), {"ok": True})
            self.assertEqual(os.environ["ONNX_KEEP_BOTH_SESSIONS"], "true")


if __name__ == "__main__":
    unittest.main()
