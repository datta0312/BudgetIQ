"""Multi-provider LLM router with invisible automatic fallback (Groq -> Gemini -> OpenRouter).

Preserves Render Free 512 MB RAM constraints using lightweight httpx clients,
tracks per-provider cooldowns and quota headers, and supports mid-stream reset
without exposing provider names or internal error details to end users.
"""

from __future__ import annotations

import json
import logging
import math
import os
import random
import threading
import time
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple

import httpx

import groq_transport
from perf_timing import elapsed_ms, record_stage

logger = logging.getLogger("budgetiq.llm_router")

DEFAULT_GROQ_MODEL = "qwen/qwen3.8-27b"
DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"
DEFAULT_OPENROUTER_MODEL = "nvidia/nemotron-3.5-super-vl:free"

_PLACEHOLDER_KEYS = {
    "",
    "your_groq_api_key_here",
    "your_gemini_api_key_here",
    "your_openrouter_api_key_here",
    "your_api_key_here",
    "paste_your_groq_api_key_here",
}

_HTTP_LOCK = threading.Lock()
_gemini_http: Optional[httpx.Client] = None
_openrouter_http: Optional[httpx.Client] = None

_COOLDOWN_LOCK = threading.Lock()
_provider_cooldowns: Dict[Tuple[str, str], float] = {}


class AllProvidersUnavailable(RuntimeError):
    """Raised when every configured LLM provider is temporarily unavailable."""

    def __init__(
        self,
        message: str = "The answer service is temporarily busy. Please try again in a moment.",
        retry_after: int = 5,
        status_code: int = 503,
    ):
        super().__init__(message)
        self.retry_after = max(1, int(retry_after))
        self.status_code = int(status_code)


class NonRecoverableProviderError(RuntimeError):
    """Raised for invalid requests, malformed context, or non-recoverable auth/config errors."""


def _is_valid_key(val: Optional[str]) -> bool:
    if not val:
        return False
    clean = val.strip()
    return bool(clean) and clean.lower() not in _PLACEHOLDER_KEYS and not clean.startswith("PASTE_")


def get_provider_configs() -> Dict[str, Dict[str, Any]]:
    """Return current provider key presence and model names without exposing secrets."""
    groq_key = os.getenv("GROQ_API_KEY", "").strip()
    gemini_key = os.getenv("GEMINI_API_KEY", "").strip()
    openrouter_key = os.getenv("OPENROUTER_API_KEY", "").strip()

    groq_model = os.getenv("GROQ_MODEL", DEFAULT_GROQ_MODEL).strip() or DEFAULT_GROQ_MODEL
    groq_vision_model = os.getenv("GROQ_VISION_MODEL", groq_model).strip() or groq_model
    gemini_model = os.getenv("GEMINI_MODEL", DEFAULT_GEMINI_MODEL).strip() or DEFAULT_GEMINI_MODEL
    openrouter_model = os.getenv("OPENROUTER_MODEL", DEFAULT_OPENROUTER_MODEL).strip() or DEFAULT_OPENROUTER_MODEL

    return {
        "groq": {
            "configured": _is_valid_key(groq_key),
            "api_key": groq_key,
            "model": groq_model,
            "vision_model": groq_vision_model,
            "vision_capable": True,
        },
        "gemini": {
            "configured": _is_valid_key(gemini_key),
            "api_key": gemini_key,
            "model": gemini_model,
            "vision_model": gemini_model,
            "vision_capable": True,
        },
        "openrouter": {
            "configured": _is_valid_key(openrouter_key),
            "api_key": openrouter_key,
            "model": openrouter_model,
            "vision_model": openrouter_model,
            "vision_capable": is_openrouter_vision_capable(openrouter_model),
        },
    }


def is_openrouter_vision_capable(model_name: str) -> bool:
    """Return True only when the configured OpenRouter model supports image input."""
    override = os.getenv("OPENROUTER_VISION_SUPPORTED", "").strip().lower()
    if override in ("true", "1", "yes"):
        return True
    if override in ("false", "0", "no"):
        return False
    low = (model_name or "").lower()
    return any(tok in low for tok in ("gemma-4", "-vl", "vision", "omni", "particle-1", "gpt-4o", "claude-3", "gemini"))


def validate_provider_keys_on_startup() -> Dict[str, bool]:
    """Log clear startup warnings for missing provider keys without ever printing key values."""
    cfg = get_provider_configs()
    status_map = {name: info["configured"] for name, info in cfg.items()}
    if not status_map["groq"]:
        logger.warning("Startup check: GROQ_API_KEY is missing or placeholder; primary Groq provider unavailable.")
    if not status_map["gemini"]:
        logger.warning("Startup check: GEMINI_API_KEY is missing; Google Gemini fallback will be skipped.")
    if not status_map["openrouter"]:
        logger.warning("Startup check: OPENROUTER_API_KEY is missing; OpenRouter fallback will be skipped.")
    configured_list = [name for name, ok in status_map.items() if ok]
    logger.info("Configured LLM provider chain: %s", " -> ".join(configured_list) if configured_list else "none")
    return status_map


def _get_gemini_client() -> httpx.Client:
    global _gemini_http
    with _HTTP_LOCK:
        if _gemini_http is None or _gemini_http.is_closed:
            _gemini_http = httpx.Client(timeout=httpx.Timeout(25.0, connect=3.0))
        return _gemini_http


def _get_openrouter_client() -> httpx.Client:
    global _openrouter_http
    with _HTTP_LOCK:
        if _openrouter_http is None or _openrouter_http.is_closed:
            _openrouter_http = httpx.Client(timeout=httpx.Timeout(25.0, connect=3.0))
        return _openrouter_http


def set_provider_cooldown(provider: str, model: str, seconds: float) -> None:
    with _COOLDOWN_LOCK:
        _provider_cooldowns[(provider, model)] = max(
            _provider_cooldowns.get((provider, model), 0.0),
            time.monotonic() + max(0.0, float(seconds)),
        )


def get_provider_wait(provider: str, model: str, api_key: str = "") -> float:
    if provider == "groq" and api_key:
        gw = groq_transport.model_wait_seconds(api_key, model, min_tokens=450)
        if gw > 0:
            return gw
    with _COOLDOWN_LOCK:
        until = _provider_cooldowns.get((provider, model), 0.0)
    return max(0.0, until - time.monotonic())


def clear_provider_cooldowns() -> None:
    with _COOLDOWN_LOCK:
        _provider_cooldowns.clear()
    groq_transport._cooldowns.clear()
    groq_transport._quota_state.clear()


def _parse_data_url(url: str) -> Tuple[str, str]:
    """Split data:<mime>;base64,<b64> into (mime_type, base64_data)."""
    if url.startswith("data:") and ";base64," in url:
        header, b64 = url.split(";base64,", 1)
        return header[5:] or "image/png", b64
    return "image/png", url


def _openai_messages_to_gemini(messages: List[Dict[str, Any]]) -> Tuple[Optional[Dict[str, Any]], List[Dict[str, Any]]]:
    """Convert OpenAI-style chat messages (text + image_url) into Gemini generateContent payload."""
    system_parts = []
    contents = []
    for msg in messages:
        role = msg.get("role", "user")
        content = msg.get("content", "")
        if role == "system":
            if isinstance(content, str) and content.strip():
                system_parts.append({"text": content})
            continue
        gem_role = "model" if role == "assistant" else "user"
        parts = []
        if isinstance(content, str):
            parts.append({"text": content})
        elif isinstance(content, list):
            for item in content:
                if not isinstance(item, dict):
                    continue
                if item.get("type") == "text":
                    parts.append({"text": str(item.get("text", ""))})
                elif item.get("type") == "image_url":
                    url = (item.get("image_url") or {}).get("url", "")
                    mime, b64 = _parse_data_url(url)
                    parts.append({"inline_data": {"mime_type": mime, "data": b64}})
        if parts:
            contents.append({"role": gem_role, "parts": parts})
    sys_inst = {"parts": system_parts} if system_parts else None
    return sys_inst, contents


def _call_gemini(
    api_key: str,
    model: str,
    messages: List[Dict[str, Any]],
    temperature: float,
    max_tokens: int,
    stream: bool,
) -> Iterator[Tuple[str, Optional[Dict[str, int]]]]:
    """Invoke Google Gemini REST API (SSE streaming or single response)."""
    sys_inst, contents = _openai_messages_to_gemini(messages)
    body: Dict[str, Any] = {
        "contents": contents,
        "generationConfig": {
            "temperature": temperature,
            "maxOutputTokens": max_tokens,
        },
    }
    if sys_inst:
        body["system_instruction"] = sys_inst

    base = f"https://generativelanguage.googleapis.com/v1beta/models/{model}"
    headers = {"x-goog-api-key": api_key, "Content-Type": "application/json"}
    client = _get_gemini_client()

    if not stream:
        t0 = time.perf_counter()
        resp = client.post(f"{base}:generateContent", headers=headers, json=body)
        _handle_http_status("gemini", model, resp)
        data = resp.json()
        text = _extract_gemini_text(data)
        usage = _extract_gemini_usage(data)
        record_stage("llm_generation", elapsed_ms(t0), f"provider=gemini model={model}")
        yield text, usage
        return

    t0 = time.perf_counter()
    first_tok = False
    usage: Optional[Dict[str, int]] = None
    with client.stream("POST", f"{base}:streamGenerateContent?alt=sse", headers=headers, json=body) as resp:
        _handle_http_status("gemini", model, resp)
        for line in resp.iter_lines():
            if not line or not line.startswith("data:"):
                continue
            raw_json = line[5:].strip()
            if not raw_json or raw_json == "[DONE]":
                continue
            try:
                chunk = json.loads(raw_json)
            except ValueError:
                continue
            txt = _extract_gemini_text(chunk)
            u = _extract_gemini_usage(chunk)
            if u:
                usage = u
            if txt:
                if not first_tok:
                    record_stage("llm_ttft", elapsed_ms(t0), f"provider=gemini model={model}")
                    first_tok = True
                yield txt, None
    record_stage("llm_generation", elapsed_ms(t0), f"provider=gemini model={model}")
    if usage is not None:
        yield "", usage


def _extract_gemini_text(payload: Dict[str, Any]) -> str:
    cands = payload.get("candidates") or []
    if not cands:
        return ""
    parts = (cands[0].get("content") or {}).get("parts") or []
    return "".join(str(p.get("text", "")) for p in parts if isinstance(p, dict) and p.get("text"))


def _extract_gemini_usage(payload: Dict[str, Any]) -> Optional[Dict[str, int]]:
    meta = payload.get("usageMetadata")
    if not isinstance(meta, dict):
        return None
    return {
        "prompt_tokens": int(meta.get("promptTokenCount", 0) or 0),
        "completion_tokens": int(meta.get("candidatesTokenCount", 0) or 0),
    }


def _call_openrouter(
    api_key: str,
    model: str,
    messages: List[Dict[str, Any]],
    temperature: float,
    max_tokens: int,
    stream: bool,
) -> Iterator[Tuple[str, Optional[Dict[str, int]]]]:
    """Invoke OpenRouter OpenAI-compatible API (SSE streaming or single response)."""
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "X-Title": "BudgetIQ",
    }
    body = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "stream": stream,
    }
    url = "https://openrouter.ai/api/v1/chat/completions"
    client = _get_openrouter_client()

    if not stream:
        t0 = time.perf_counter()
        resp = client.post(url, headers=headers, json=body)
        _handle_http_status("openrouter", model, resp)
        data = resp.json()
        choices = data.get("choices") or []
        text = ((choices[0].get("message") or {}).get("content") or "") if choices else ""
        u = data.get("usage")
        usage = {
            "prompt_tokens": int(u.get("prompt_tokens", 0) or 0),
            "completion_tokens": int(u.get("completion_tokens", 0) or 0),
        } if isinstance(u, dict) else None
        record_stage("llm_generation", elapsed_ms(t0), f"provider=openrouter model={model}")
        yield text, usage
        return

    t0 = time.perf_counter()
    first_tok = False
    usage: Optional[Dict[str, int]] = None
    with client.stream("POST", url, headers=headers, json=body) as resp:
        _handle_http_status("openrouter", model, resp)
        for line in resp.iter_lines():
            if not line or not line.startswith("data:"):
                continue
            raw_json = line[5:].strip()
            if not raw_json or raw_json == "[DONE]":
                continue
            try:
                chunk = json.loads(raw_json)
            except ValueError:
                continue
            if chunk.get("error"):
                err_code = int((chunk["error"] or {}).get("code", 500) or 500)
                if err_code == 429 or err_code >= 500:
                    set_provider_cooldown("openrouter", model, 5.0)
                    raise groq_transport.GroqUnavailable("Provider temporarily busy.", 5, err_code)
                raise NonRecoverableProviderError("Invalid request.")
            choices = chunk.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                txt = delta.get("content")
                if txt:
                    if not first_tok:
                        record_stage("llm_ttft", elapsed_ms(t0), f"provider=openrouter model={model}")
                        first_tok = True
                    yield txt, None
            u = chunk.get("usage")
            if isinstance(u, dict):
                usage = {
                    "prompt_tokens": int(u.get("prompt_tokens", 0) or 0),
                    "completion_tokens": int(u.get("completion_tokens", 0) or 0),
                }
    record_stage("llm_generation", elapsed_ms(t0), f"provider=openrouter model={model}")
    if usage is not None:
        yield "", usage


def _handle_http_status(provider: str, model: str, resp: httpx.Response) -> None:
    code = resp.status_code
    if code < 400:
        return
    ra = groq_transport.retry_after_seconds(resp.headers)
    if code == 429:
        wait_s = ra if ra is not None else 5.0
        set_provider_cooldown(provider, model, wait_s)
        raise groq_transport.GroqUnavailable(f"Provider rate-limited", wait_s, 429)
    if code >= 500:
        set_provider_cooldown(provider, model, 3.0)
        raise groq_transport.GroqUnavailable(f"Provider temporary error", 3, code)
    if code in (401, 403):
        raise NonRecoverableProviderError(f"Authentication failed for configured provider '{provider}'.")
    raise NonRecoverableProviderError(f"Provider '{provider}' rejected request (HTTP {code}).")


def _build_provider_chain(
    requires_vision: bool = False,
    primary_groq_key: Optional[str] = None,
    primary_groq_model: Optional[str] = None,
) -> List[Tuple[str, str, str]]:
    """Return ordered list of (provider_name, api_key, model_name)."""
    cfg = get_provider_configs()
    chain: List[Tuple[str, str, str]] = []
    for name in ("groq", "gemini", "openrouter"):
        info = cfg[name]
        api_key = primary_groq_key if (name == "groq" and primary_groq_key) else info["api_key"]
        configured = _is_valid_key(api_key) if name == "groq" else info["configured"]
        if not configured:
            continue
        if requires_vision and not info["vision_capable"]:
            continue
        if name == "groq" and primary_groq_model and not requires_vision:
            chosen_model = primary_groq_model
        else:
            chosen_model = info["vision_model"] if requires_vision else info["model"]
        chain.append((name, api_key, chosen_model))
    return chain


def _call_groq_single(
    groq_client: Any,
    model: str,
    messages: List[Dict[str, Any]],
    temperature: float,
    max_tokens: int,
    stream: bool,
) -> Iterator[Tuple[str, Optional[Dict[str, int]]]]:
    options = dict(model=model, messages=messages, temperature=temperature, max_tokens=max_tokens)
    if not stream:
        is_sdk = type(groq_client).__module__.startswith("groq")
        if is_sdk:
            options["stream"] = True
        resp = groq_transport.complete(groq_client, **options)
        u = getattr(resp, "usage", None)
        usage = {
            "prompt_tokens": int(getattr(u, "prompt_tokens", 0) or 0),
            "completion_tokens": int(getattr(u, "completion_tokens", 0) or 0),
        } if u else None
        text = (resp.choices[0].message.content or "").strip() if getattr(resp, "choices", None) else ""
        yield text, usage
        return

    for tok, u in groq_transport.stream_complete(groq_client, **options):
        usage = {
            "prompt_tokens": int(getattr(u, "prompt_tokens", 0) or 0),
            "completion_tokens": int(getattr(u, "completion_tokens", 0) or 0),
        } if u else None
        yield tok, usage


def stream_with_provider_fallback(
    *,
    messages: List[Dict[str, Any]],
    temperature: float = 0.2,
    max_tokens: int = 512,
    requires_vision: bool = False,
    primary_groq_key: Optional[str] = None,
    primary_groq_model: Optional[str] = None,
    groq_client_factory: Optional[Callable[[str], Any]] = None,
    status_cb: Optional[Callable[[Dict[str, Any]], None]] = None,
    cancel_event: Optional[Any] = None,
    wait_budget_s: Optional[float] = None,
) -> Iterator[Tuple[str, Any]]:
    """Stream tokens across Groq -> Gemini -> OpenRouter with invisible fallback & mid-stream reset.

    Yields:
      ("reset", {"detail": "Preparing your answer..."}) when restarting after partial tokens fail
      ("token", {"token": "..."}) for each generated text chunk
      ("done_meta", {"model": used_model, "provider": used_provider, "usage": usage_dict})
    """
    chain = _build_provider_chain(
        requires_vision=requires_vision,
        primary_groq_key=primary_groq_key,
        primary_groq_model=primary_groq_model,
    )
    if not chain:
        raise AllProvidersUnavailable(
            "No compatible LLM provider is currently configured. Please configure GROQ_API_KEY, GEMINI_API_KEY, or OPENROUTER_API_KEY."
        )

    budget = (
        float(os.getenv("LLM_QUEUE_WAIT_BUDGET_SECONDS", os.getenv("GROQ_QUEUE_WAIT_BUDGET_SECONDS", "45")))
        if wait_budget_s is None
        else max(0.0, float(wait_budget_s))
    )
    started = time.monotonic()
    last_status_code = 503
    last_retry_after = 5

    # Try at most two rounds: immediate pass over ready providers, then bounded cooldown wait if all busy.
    for round_idx in range(2):
        # Sort by shortest wait so ready providers run first while preserving Groq -> Gemini -> OpenRouter order on ties
        ordered = sorted(chain, key=lambda item: (0 if get_provider_wait(item[0], item[2], item[1]) <= 0.05 else 1))
        for idx, (provider, api_key, model) in enumerate(ordered):
            if cancel_event is not None and cancel_event.is_set():
                raise groq_transport.GroqUnavailable("Request cancelled by user.", 1, 499)

            wait_s = get_provider_wait(provider, model, api_key)
            if wait_s > 0.05:
                if round_idx == 0 and idx < len(ordered) - 1:
                    # Another provider might be ready right now — skip immediately without sleeping
                    continue
                remaining_budget = budget - (time.monotonic() - started)
                if wait_s > remaining_budget:
                    last_status_code = 429
                    last_retry_after = max(1, math.ceil(wait_s))
                    continue
                if status_cb:
                    status_cb({"status": "preparing", "detail": "Preparing your answer..."})
                if not groq_transport._sleep_cancelable(wait_s + random.uniform(0.05, 0.2), cancel_event):
                    raise groq_transport.GroqUnavailable("Request cancelled by user.", 1, 499)

            sent_partial = False
            usage_final = None
            try:
                if provider == "groq":
                    if groq_client_factory is None:
                        from groq import Groq
                        from services.chat_service import _get_groq_client
                        client = _get_groq_client(Groq, api_key)
                    else:
                        client = groq_client_factory(api_key)
                    gen = _call_groq_single(client, model, messages, temperature, max_tokens, stream=True)
                elif provider == "gemini":
                    gen = _call_gemini(api_key, model, messages, temperature, max_tokens, stream=True)
                else:
                    gen = _call_openrouter(api_key, model, messages, temperature, max_tokens, stream=True)

                for tok, usage in gen:
                    if cancel_event is not None and cancel_event.is_set():
                        raise groq_transport.GroqUnavailable("Request cancelled by user.", 1, 499)
                    if tok:
                        sent_partial = True
                        yield "token", {"token": tok}
                    if usage is not None:
                        usage_final = usage
                yield "done_meta", {"provider": provider, "model": model, "usage": usage_final}
                return
            except GeneratorExit:
                raise
            except NonRecoverableProviderError:
                raise
            except (httpx.TimeoutException, httpx.ConnectError, httpx.NetworkError, groq_transport.GroqUnavailable) as exc:
                sc = getattr(exc, "status_code", None)
                if sc == 499:
                    raise
                if sc in (429, 503):
                    last_status_code = sc
                    last_retry_after = int(getattr(exc, "retry_after", 3) or 3)
                logger.warning("Provider '%s' (%s) unavailable during stream: %s; switching invisibly.", provider, model, type(exc).__name__)
                set_provider_cooldown(provider, model, getattr(exc, "retry_after", 3) or 3)
                if sent_partial:
                    # Discard incomplete answer on frontend and restart cleanly with next provider
                    yield "reset", {"detail": "Preparing your answer..."}
                elif status_cb:
                    status_cb({"status": "preparing", "detail": "Preparing your answer..."})
                continue
            except Exception as exc:
                err_name = type(exc).__name__
                status_code = getattr(exc, "status_code", None)
                if "RateLimit" in err_name or status_code == 429:
                    last_status_code = 429
                    last_retry_after = 5
                    set_provider_cooldown(provider, model, 5.0)
                    if sent_partial:
                        yield "reset", {"detail": "Preparing your answer..."}
                    elif status_cb:
                        status_cb({"status": "preparing", "detail": "Preparing your answer..."})
                    continue
                if status_code in (400, 401, 403, 404, 422) or "Authentication" in err_name or "BadRequest" in err_name or "APIStatus" in err_name:
                    raise
                logger.warning("Provider '%s' (%s) failed (%s); switching invisibly.", provider, model, err_name)
                set_provider_cooldown(provider, model, 3.0)
                if sent_partial:
                    yield "reset", {"detail": "Preparing your answer..."}
                elif status_cb:
                    status_cb({"status": "preparing", "detail": "Preparing your answer..."})
                continue

    raise AllProvidersUnavailable(
        "The answer service is temporarily busy. Please try again in a moment.",
        retry_after=last_retry_after,
        status_code=last_status_code,
    )


def complete_with_provider_fallback(
    *,
    messages: List[Dict[str, Any]],
    temperature: float = 0.2,
    max_tokens: int = 512,
    requires_vision: bool = False,
    primary_groq_key: Optional[str] = None,
    primary_groq_model: Optional[str] = None,
    groq_client_factory: Optional[Callable[[str], Any]] = None,
    cancel_event: Optional[Any] = None,
    wait_budget_s: Optional[float] = None,
) -> Dict[str, Any]:
    """Non-streaming completion across Groq -> Gemini -> OpenRouter with invisible fallback."""
    parts: List[str] = []
    meta: Dict[str, Any] = {"provider": None, "model": None, "usage": None}
    for ev, payload in stream_with_provider_fallback(
        messages=messages,
        temperature=temperature,
        max_tokens=max_tokens,
        requires_vision=requires_vision,
        primary_groq_key=primary_groq_key,
        primary_groq_model=primary_groq_model,
        groq_client_factory=groq_client_factory,
        cancel_event=cancel_event,
        wait_budget_s=wait_budget_s,
    ):
        if ev == "reset":
            parts.clear()
        elif ev == "token":
            parts.append(payload["token"])
        elif ev == "done_meta":
            meta = payload
    return {"text": "".join(parts).strip(), **meta}
