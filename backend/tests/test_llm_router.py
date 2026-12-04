"""Comprehensive tests for invisible multi-provider LLM fallback (Groq -> Gemini -> OpenRouter)."""
import json
import os
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import httpx

import groq_transport
from services import llm_router


def _fake_groq_client(handler):
    from groq import Groq
    return Groq(
        api_key="gsk_test_secret_123456",
        max_retries=0,
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    )


class TestMultiProviderFallback(unittest.TestCase):
    def setUp(self):
        llm_router.clear_provider_cooldowns()
        self.env_patch = patch.dict(os.environ, {
            "GROQ_API_KEY": "gsk_test_secret_123456",
            "GEMINI_API_KEY": "AIza_test_secret_123456",
            "OPENROUTER_API_KEY": "sk-or-test_secret_123456",
            "GROQ_MODEL": "qwen/qwen3.8-27b",
            "GEMINI_MODEL": "gemini-2.5-flash",
            "OPENROUTER_MODEL": "google/gemma-4-26b-a4b-it:free",
            "LLM_QUEUE_WAIT_BUDGET_SECONDS": "0",
            "GROQ_MAX_RETRIES": "0",
        })
        self.env_patch.start()
        self.addCleanup(self.env_patch.stop)

    def test_1_groq_success(self):
        class OkStream(httpx.SyncByteStream):
            def __iter__(self):
                yield b'data: {"choices":[{"index":0,"delta":{"content":"Groq answer"}}]}\n\n'
                yield b'data: [DONE]\n\n'
        client = _fake_groq_client(lambda _: httpx.Response(200, stream=OkStream(), headers={"content-type": "text/event-stream"}))
        self.addCleanup(client.close)

        res = llm_router.complete_with_provider_fallback(
            messages=[{"role": "user", "content": "Capex?"}],
            groq_client_factory=lambda _: client,
        )
        self.assertEqual(res["provider"], "groq")
        self.assertEqual(res["text"], "Groq answer")

    def test_2_groq_429_falls_back_to_gemini_invisibly(self):
        client = _fake_groq_client(lambda _: httpx.Response(429, headers={"retry-after": "30"}, json={"error": {"message": "rate limit"}}))
        self.addCleanup(client.close)

        def fake_gemini(api_key, model, messages, temperature, max_tokens, stream):
            yield "Gemini ", None
            yield "answer", {"prompt_tokens": 10, "completion_tokens": 2}

        with patch.object(llm_router, "_call_gemini", side_effect=fake_gemini):
            res = llm_router.complete_with_provider_fallback(
                messages=[{"role": "user", "content": "Capex?"}],
                groq_client_factory=lambda _: client,
            )
        self.assertEqual(res["provider"], "gemini")
        self.assertEqual(res["text"], "Gemini answer")

    def test_3_groq_timeout_falls_back_to_gemini(self):
        def timeout_handler(_):
            raise httpx.ReadTimeout("timed out")
        client = _fake_groq_client(timeout_handler)
        self.addCleanup(client.close)

        with patch.object(llm_router, "_call_gemini", return_value=iter([("Gemini after timeout", None)])):
            res = llm_router.complete_with_provider_fallback(
                messages=[{"role": "user", "content": "Capex?"}],
                groq_client_factory=lambda _: client,
            )
        self.assertEqual(res["provider"], "gemini")
        self.assertEqual(res["text"], "Gemini after timeout")

    def test_4_groq_5xx_falls_back_to_gemini(self):
        client = _fake_groq_client(lambda _: httpx.Response(503, json={"error": {"message": "bad gateway"}}))
        self.addCleanup(client.close)

        with patch.object(llm_router, "_call_gemini", return_value=iter([("Gemini after 503", None)])):
            res = llm_router.complete_with_provider_fallback(
                messages=[{"role": "user", "content": "Capex?"}],
                groq_client_factory=lambda _: client,
            )
        self.assertEqual(res["provider"], "gemini")
        self.assertEqual(res["text"], "Gemini after 503")

    def test_5_gemini_429_falls_back_to_openrouter(self):
        client = _fake_groq_client(lambda _: httpx.Response(429, headers={"retry-after": "20"}, json={}))
        self.addCleanup(client.close)

        def fail_gemini(*args, **kwargs):
            raise groq_transport.GroqUnavailable("Gemini 429", 20, 429)

        with patch.object(llm_router, "_call_gemini", side_effect=fail_gemini), \
             patch.object(llm_router, "_call_openrouter", return_value=iter([("OpenRouter answer", None)])):
            res = llm_router.complete_with_provider_fallback(
                messages=[{"role": "user", "content": "Capex?"}],
                groq_client_factory=lambda _: client,
            )
        self.assertEqual(res["provider"], "openrouter")
        self.assertEqual(res["text"], "OpenRouter answer")

    def test_6_all_three_providers_unavailable_hides_provider_names(self):
        client = _fake_groq_client(lambda _: httpx.Response(429, headers={"retry-after": "20"}, json={}))
        self.addCleanup(client.close)

        def fail_http(*args, **kwargs):
            raise groq_transport.GroqUnavailable("Rate limited", 20, 429)

        with patch.object(llm_router, "_call_gemini", side_effect=fail_http), \
             patch.object(llm_router, "_call_openrouter", side_effect=fail_http):
            with self.assertRaises(llm_router.AllProvidersUnavailable) as ctx:
                llm_router.complete_with_provider_fallback(
                    messages=[{"role": "user", "content": "Capex?"}],
                    groq_client_factory=lambda _: client,
                )
        msg = str(ctx.exception).lower()
        for forbidden in ("groq", "gemini", "openrouter", "429"):
            self.assertNotIn(forbidden, msg)

    def test_7_provider_quota_recovery_after_cooldown(self):
        llm_router.set_provider_cooldown("groq", "qwen/qwen3.8-27b", 0.05)
        import time
        time.sleep(0.07)
        self.assertEqual(llm_router.get_provider_wait("groq", "qwen/qwen3.8-27b"), 0.0)

    def test_11_partial_stream_failure_emits_reset_and_restarts_cleanly(self):
        class PartialThenDropStream(httpx.SyncByteStream):
            def __iter__(self):
                yield b'data: {"choices":[{"index":0,"delta":{"content":"Partial groq "}}]}\n\n'
                raise httpx.ReadTimeout("stream dropped mid-generation")

        client = _fake_groq_client(lambda _: httpx.Response(200, stream=PartialThenDropStream(), headers={"content-type": "text/event-stream"}))
        self.addCleanup(client.close)

        with patch.object(llm_router, "_call_gemini", return_value=iter([("Clean Gemini answer", None)])):
            events = list(llm_router.stream_with_provider_fallback(
                messages=[{"role": "user", "content": "Capex?"}],
                groq_client_factory=lambda _: client,
            ))
        names = [e[0] for e in events]
        self.assertIn("reset", names)
        reset_idx = names.index("reset")
        after_reset_tokens = "".join(e[1]["token"] for e in events[reset_idx + 1:] if e[0] == "token")
        self.assertEqual(after_reset_tokens, "Clean Gemini answer")

    def test_14_image_fallback_skips_text_only_openrouter_model(self):
        with patch.dict(os.environ, {"OPENROUTER_MODEL": "liquid/lfm-3-1.7b:free"}):
            chain = llm_router._build_provider_chain(requires_vision=True)
        providers = [p for p, _, _ in chain]
        self.assertEqual(providers, ["groq", "gemini"])
        self.assertNotIn("openrouter", providers)

    def test_16_api_keys_not_logged_or_exposed_in_frontend(self):
        with self.assertLogs("budgetiq.llm_router", level="INFO") as logs:
            llm_router.validate_provider_keys_on_startup()
        joined = "\n".join(logs.output)
        self.assertNotIn("gsk_test_secret_123456", joined)
        self.assertNotIn("AIza_test_secret_123456", joined)
        self.assertNotIn("sk-or-test_secret_123456", joined)

        src_dir = Path(__file__).resolve().parent.parent.parent / "src"
        for js_file in src_dir.rglob("*.js*"):
            text = js_file.read_text(encoding="utf-8", errors="ignore")
            self.assertNotIn("GEMINI_API_KEY", text)
            self.assertNotIn("OPENROUTER_API_KEY", text)
            self.assertNotIn("GROQ_API_KEY", text)

    def test_non_recoverable_auth_error_does_not_switch_providers(self):
        from groq import AuthenticationError
        client = _fake_groq_client(lambda _: httpx.Response(401, json={"error": {"message": "bad key"}}))
        self.addCleanup(client.close)
        with patch.object(llm_router, "_call_gemini") as mock_gem:
            with self.assertRaises(AuthenticationError):
                llm_router.complete_with_provider_fallback(
                    messages=[{"role": "user", "content": "Capex?"}],
                    groq_client_factory=lambda _: client,
                )
            mock_gem.assert_not_called()


if __name__ == "__main__":
    unittest.main()
