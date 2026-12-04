"""Tests for POST /chat/stream SSE endpoint, disconnection cleanup, caching, and rate limits."""
import json
import os
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import httpx
from fastapi.testclient import TestClient

import groq_transport
import main


def _parse_sse(raw_text: str):
    events = []
    for frame in raw_text.strip().split("\n\n"):
        if not frame.strip():
            continue
        ev_name = "message"
        data_lines = []
        for line in frame.splitlines():
            if line.startswith("event:"):
                ev_name = line[6:].strip()
            elif line.startswith("data:"):
                data_lines.append(line[5:].strip())
        if data_lines:
            events.append((ev_name, json.loads("\n".join(data_lines))))
    return events


class TestChatStreaming(unittest.TestCase):
    def setUp(self):
        from services import llm_router
        llm_router.clear_provider_cooldowns()
        from caching.cache_service import get_cache_instance
        get_cache_instance().clear()

    def test_sse_token_by_token_streaming_and_citations(self):
        class StreamBody(httpx.SyncByteStream):
            closed = False

            def __iter__(self):
                yield b'data: {"choices":[{"index":0,"delta":{"content":"Capital "}}]}\n\n'
                yield b'data: {"choices":[{"index":0,"delta":{"content":"expenditure "}}]}\n\n'
                yield b'data: {"choices":[{"index":0,"delta":{"content":"is Rs 11 lakh crore."}}]}\n\n'
                yield b'data: [DONE]\n\n'

            def close(self):
                self.closed = True

        body = StreamBody()
        client = groq_transport.Groq if hasattr(groq_transport, "Groq") else None
        from groq import Groq
        mock_http = httpx.Client(transport=httpx.MockTransport(
            lambda _: httpx.Response(200, stream=body, headers={"content-type": "text/event-stream"})
        ))
        sdk_client = Groq(api_key="unit-test-key", max_retries=0, http_client=mock_http)
        self.addCleanup(sdk_client.close)

        vector = MagicMock()
        vector.similarity_search.return_value = {
            "results": [
                {
                    "text": "Capital expenditure is Rs 11 lakh crore.",
                    "title": "Budget Speech 2026-27",
                    "financial_year": "2026-27",
                    "page_number": 23,
                    "chunk_id": "bs-2026-27-c0058",
                    "document_id": "bs-2026-27",
                    "similarity_score": 0.88,
                }
            ]
        }

        from services import chat_service
        with patch.dict(os.environ, {
                 "GROQ_QUEUE_WAIT_BUDGET_SECONDS": "0",
                 "GROQ_FALLBACK_MODELS": "none",
                 "GEMINI_API_KEY": "",
                 "OPENROUTER_API_KEY": "",
             }), \
             patch.object(chat_service, "get_groq_config", return_value=("unit-test-key", "qwen/qwen3.8-27b")), \
             patch.object(chat_service, "_get_groq_client", return_value=sdk_client), \
             patch.object(chat_service.VectorService, "get_instance", return_value=vector), \
             patch("reranking.config.RerankingConfig.RERANKING_ENABLED", False), \
             TestClient(main.app) as api_client:
            resp = api_client.post(
                "/chat/stream",
                json={"question": "What is capex?", "financial_year": "2026-27"},
            )
            self.assertEqual(resp.status_code, 200)
            self.assertIn("text/event-stream", resp.headers["content-type"])
            req_id = resp.headers["x-request-id"]
            events = _parse_sse(resp.text)

            tokens = [d["token"] for name, d in events if name == "token"]
            self.assertEqual(tokens, ["Capital ", "expenditure ", "is Rs 11 lakh crore."])
            done = [d for name, d in events if name == "done"][0]
            self.assertEqual(done["request_id"], req_id)
            self.assertEqual(done["answer"], "Capital expenditure is Rs 11 lakh crore.")
            self.assertEqual(done["financial_year"], "2026-27")
            self.assertEqual(done["sources"][0]["page_number"], 23)
            self.assertTrue(body.closed)
            self.assertEqual(vector.similarity_search.call_args.kwargs["financial_year"], "2026-27")

            # Second identical call hits response cache fast path via SSE
            cached_resp = api_client.post(
                "/chat/stream",
                json={"question": "What is capex?", "financial_year": "2026-27"},
            )
            self.assertEqual(cached_resp.status_code, 200)
            cached_events = _parse_sse(cached_resp.text)
            cached_done = [d for name, d in cached_events if name == "done"][0]
            self.assertTrue(cached_done["cached"])

    def test_sse_rate_limit_emits_error_event_and_releases_gate(self):
        from groq import Groq
        mock_http = httpx.Client(transport=httpx.MockTransport(
            lambda _: httpx.Response(429, headers={"retry-after": "15"}, json={"error": {"message": "rate limited"}})
        ))
        sdk_client = Groq(api_key="unit-test-key", max_retries=0, http_client=mock_http)
        self.addCleanup(sdk_client.close)

        vector = MagicMock()
        vector.similarity_search.return_value = {
            "results": [{"text": "Budget excerpt", "financial_year": "2026-27", "page_number": 1, "chunk_id": "c1"}]
        }

        from services import chat_service
        with patch.dict(os.environ, {
                 "GROQ_QUEUE_WAIT_BUDGET_SECONDS": "0",
                 "GROQ_FALLBACK_MODELS": "none",
                 "GEMINI_API_KEY": "",
                 "OPENROUTER_API_KEY": "",
             }), \
             patch.object(chat_service, "get_groq_config", return_value=("unit-test-key", "qwen/qwen3.8-27b")), \
             patch.object(chat_service, "_get_groq_client", return_value=sdk_client), \
             patch.object(chat_service.VectorService, "get_instance", return_value=vector), \
             patch("reranking.config.RerankingConfig.RERANKING_ENABLED", False), \
             TestClient(main.app) as api_client:
            resp = api_client.post("/chat/stream", json={"question": "Rate limit test"})
            self.assertEqual(resp.status_code, 200)
            events = _parse_sse(resp.text)
            err = [d for name, d in events if name == "error"][0]
            self.assertEqual(err["status"], 429)
            self.assertEqual(err["retry_after"], 15)
            self.assertFalse(main._work_gate.locked())

    def test_sse_client_disconnection_closes_stream_and_releases_locks(self):
        closed_flag = {"closed": False}

        def fake_gen(*args, **kwargs):
            try:
                yield "meta", {"cached": False, "mode": "rag"}
                yield "token", {"token": "part1 "}
                yield "token", {"token": "part2"}
            finally:
                closed_flag["closed"] = True

        async def disconnect_after_first_token(self):
            disconnect_after_first_token.calls += 1
            return disconnect_after_first_token.calls >= 3

        disconnect_after_first_token.calls = 0

        from services import chat_service
        with patch.object(chat_service, "iter_rag_chat_stream", side_effect=fake_gen), \
             patch("starlette.requests.Request.is_disconnected", disconnect_after_first_token), \
             TestClient(main.app) as api_client:
            resp = api_client.post("/chat/stream", json={"question": "Disconnect test"})
            self.assertEqual(resp.status_code, 200)
            events = _parse_sse(resp.text)
            self.assertEqual(len([e for e in events if e[0] == "done"]), 0)
            self.assertTrue(closed_flag["closed"])
            self.assertFalse(main._work_gate.locked())


if __name__ == "__main__":
    unittest.main()
