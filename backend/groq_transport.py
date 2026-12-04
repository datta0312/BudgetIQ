"""Shared Groq admission, deadline, telemetry and bounded retry policy.

No SDK retries. One in-flight network operation per process, with no unbounded
executor queue. A timed-out result is discarded, never cached or retried.
"""
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeout
import contextvars
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import hashlib
import json
import logging
import math
import os
import random
import threading
import time
from types import SimpleNamespace

from perf_timing import record_stage

logger = logging.getLogger("budgetiq.groq")
_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="groq-network")
_network_slot = threading.BoundedSemaphore(1)
_lock = threading.Lock()
_cooldowns = {}
_quota_state = {}


def _parse_duration_seconds(value):
    if not value:
        return None
    text = str(value).strip().lower()
    total = 0.0
    num = ""
    i = 0
    try:
        while i < len(text):
            ch = text[i]
            if ch.isdigit() or ch == ".":
                num += ch
                i += 1
            elif text[i:i+2] == "ms":
                total += float(num or 0) / 1000.0
                num = ""
                i += 2
            elif ch == "h":
                total += float(num or 0) * 3600.0
                num = ""
                i += 1
            elif ch == "m":
                total += float(num or 0) * 60.0
                num = ""
                i += 1
            elif ch == "s":
                total += float(num or 0)
                num = ""
                i += 1
            else:
                i += 1
        if num:
            total += float(num)
        return max(0.0, total) if math.isfinite(total) else None
    except ValueError:
        return None


def record_rate_limits(api_key, model, headers):
    if not headers:
        return
    norm = {str(k).lower(): v for k, v in headers.items()}
    rem_tok = norm.get("x-ratelimit-remaining-tokens")
    lim_tok = norm.get("x-ratelimit-limit-tokens")
    rst_tok = _parse_duration_seconds(norm.get("x-ratelimit-reset-tokens"))
    rem_req = norm.get("x-ratelimit-remaining-requests")
    if rem_tok is None and rem_req is None:
        return
    now = time.monotonic()
    with _lock:
        entry = _quota_state.setdefault(_key(api_key, model), {})
        if rem_tok is not None:
            try:
                entry["remaining_tokens"] = int(rem_tok)
            except ValueError:
                pass
        if lim_tok is not None:
            try:
                entry["limit_tokens"] = int(lim_tok)
            except ValueError:
                pass
        if rst_tok is not None:
            entry["tokens_reset_at"] = now + rst_tok
        if rem_req is not None:
            try:
                entry["remaining_requests"] = int(rem_req)
            except ValueError:
                pass


def get_fallback_models():
    raw = os.getenv("GROQ_FALLBACK_MODELS", "openai/gpt-oss-20b").strip()
    if not raw or raw.lower() in ("none", "off", "false"):
        return []
    return [m.strip() for m in raw.split(",") if m.strip()]


def model_wait_seconds(api_key, model, min_tokens=450):
    now = time.monotonic()
    with _lock:
        k = _key(api_key, model)
        cd_wait = max(0.0, _cooldowns.get(k, 0.0) - now)
        q = _quota_state.get(k, {})
        tok_wait = 0.0
        rem = q.get("remaining_tokens")
        rst_at = q.get("tokens_reset_at", 0.0)
        if rem is not None and rem < min_tokens and rst_at > now:
            tok_wait = rst_at - now
        return max(cd_wait, tok_wait)


def select_scheduled_model(api_key, primary_model, fallback_models=None, min_tokens=450):
    candidates = [primary_model]
    for fb in (fallback_models if fallback_models is not None else get_fallback_models()):
        if fb and fb not in candidates:
            candidates.append(fb)
    best_model = primary_model
    best_wait = model_wait_seconds(api_key, primary_model, min_tokens)
    if best_wait <= 0.05:
        return primary_model, 0.0
    for candidate in candidates[1:]:
        w = model_wait_seconds(api_key, candidate, min_tokens)
        if w <= 0.05:
            return candidate, 0.0
        if w < best_wait:
            best_model, best_wait = candidate, w
    return best_model, best_wait


class GroqUnavailable(RuntimeError):
    def __init__(self, message, retry_after=2, status_code=503):
        super().__init__(message)
        self.retry_after = max(1, math.ceil(retry_after))
        self.status_code = status_code


def _number(name, default, low, high):
    try:
        value = float(os.getenv(name, str(default)))
        return min(high, max(low, value)) if math.isfinite(value) else default
    except ValueError:
        return default


def retry_after_seconds(headers):
    value = headers.get("retry-after")
    try:
        seconds = float(value)
        return max(0, seconds) if math.isfinite(seconds) else None
    except (TypeError, ValueError):
        try:
            date = parsedate_to_datetime(value)
            if date.tzinfo is None:
                date = date.replace(tzinfo=timezone.utc)
            return max(0, (date - datetime.now(timezone.utc)).total_seconds())
        except (TypeError, ValueError, OverflowError):
            return None


def _key(api_key, model):
    return hashlib.sha256(api_key.encode()).digest(), model


def check_available(api_key, model):
    with _lock:
        remaining = _cooldowns.get(_key(api_key, model), 0) - time.monotonic()
    if remaining > 0:
        raise GroqUnavailable(
            f"The answer service is temporarily rate-limited. Please try again in {math.ceil(remaining)} seconds.",
            remaining, 429)


def _cooldown(api_key, model, seconds):
    with _lock:
        now = time.monotonic()
        for key in list(_cooldowns):
            if _cooldowns[key] <= now:
                del _cooldowns[key]
        key = _key(api_key, model)
        _cooldowns[key] = max(_cooldowns.get(key, 0), now + seconds)


def _attempt(client, kwargs, deadline, started):
    """The worker owns and closes the response even if its caller times out."""
    stream = None
    headers = {}
    try:
        # HTTPX timeouts bound individual socket operations; the caller also has
        # an absolute deadline, including retry sleeps and stream consumption.
        import httpx
        if time.monotonic() >= deadline:
            raise GroqUnavailable("The answer service took too long. Please try again shortly.")
        remaining = max(0.01, deadline - time.monotonic())
        options = dict(kwargs, timeout=httpx.Timeout(remaining, connect=min(2, remaining)))
        is_sdk = type(client).__module__.startswith("groq")
        if is_sdk and not kwargs.get("stream"):
            raw = client.chat.completions.with_raw_response.create(**options)
            headers = dict(raw.headers)
            response = raw.parse()
        else:
            response = client.chat.completions.create(**options)
        if not kwargs.get("stream"):
            return response, headers
        stream = response
        headers = dict(getattr(getattr(stream, "response", None), "headers", {}) or {})
        parts, usage = [], None
        for chunk in stream:
            if time.monotonic() >= deadline:
                raise GroqUnavailable("The answer service took too long. Please try again shortly.")
            choices = getattr(chunk, "choices", None) or []
            if choices:
                content = getattr(choices[0].delta, "content", None)
                if content:
                    if not parts:
                        record_stage("groq_ttft", (time.monotonic() - started) * 1000)
                    parts.append(content)
            usage = getattr(chunk, "usage", None) or getattr(getattr(chunk, "x_groq", None), "usage", None) or usage
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="".join(parts)))], usage=usage), headers
    finally:
        if stream is not None:
            stream.close()


def complete(client, **kwargs):
    api_key = str(getattr(client, "api_key", ""))
    model = kwargs["model"]
    check_available(api_key, model)
    started = time.monotonic()
    budget = _number("GROQ_DEADLINE_SECONDS", 6, 0.1, 10)
    wait_budget = _number("GROQ_RETRY_WAIT_SECONDS", 0.75, 0, 1.5)
    max_retries = int(_number("GROQ_MAX_RETRIES", 1, 0, 2))
    deadline, slept = started + budget, 0.0
    for retry in range(max_retries + 1):
        if not _network_slot.acquire(blocking=False):
            raise GroqUnavailable("The answer service is processing another request. Please retry shortly.")
        attempt_start = time.monotonic()
        context = contextvars.copy_context()
        future = _pool.submit(context.run, _attempt, client, kwargs, deadline, started)
        future.add_done_callback(lambda _: _network_slot.release())
        status, headers, error, duration_ms = None, {}, None, None
        try:
            response, headers = future.result(timeout=max(0.001, deadline - time.monotonic()))
            record_rate_limits(api_key, model, headers)
            status = 200
            return response
        except FutureTimeout:
            error = "deadline"
            raise GroqUnavailable("The answer service took too long. Please try again shortly.") from None
        except Exception as exc:
            duration_ms = (time.monotonic() - attempt_start) * 1000
            status = getattr(exc, "status_code", None)
            headers = dict(getattr(getattr(exc, "response", None), "headers", {}) or {})
            retry_after = retry_after_seconds(headers)
            error = type(exc).__name__
            if status == 429:
                cooldown = retry_after if retry_after is not None else 2.0
                _cooldown(api_key, model, cooldown)
            # Never retry partially consumed streams, network timeouts, auth or
            # malformed requests. Only explicit pre-generation 429/5xx statuses.
            if status is None:
                if isinstance(exc, GroqUnavailable):
                    raise
                raise GroqUnavailable("The answer service could not be reached in time. Please retry shortly.") from exc
            if status != 429 and status < 500:
                raise
            delay = max(retry_after or 0, 0.15 * (2 ** retry) + random.uniform(0, 0.1))
            can_retry = (retry < max_retries and slept + delay <= wait_budget
                         and time.monotonic() + delay + 0.1 < deadline)
            if not can_retry:
                if status == 429:
                    raise GroqUnavailable(
                        f"The answer service is temporarily rate-limited. Please try again in {math.ceil(cooldown)} seconds.",
                        cooldown, 429) from None
                raise GroqUnavailable("The answer service is temporarily unavailable. Please retry shortly.") from None
            time.sleep(delay)
            slept += delay
        finally:
            logger.info("groq_attempt %s", json.dumps({
                "model": model, "status": status, "duration_ms": round(duration_ms if duration_ms is not None else (time.monotonic()-attempt_start)*1000, 2),
                "retry_count": retry, "retry_after_seconds": retry_after_seconds(headers),
                "total_ms": round((time.monotonic()-started)*1000, 2), "error_type": error,
                "rate_limits": {k: v for k, v in headers.items() if k.lower().startswith("x-ratelimit-")},
            }))


def stream_complete(client, **kwargs):
    """Yield (token_text, usage_or_none) progressively with bounded retry and resource cleanup."""
    import httpx
    api_key = str(getattr(client, "api_key", ""))
    model = kwargs["model"]
    check_available(api_key, model)
    started = time.monotonic()
    budget = _number("GROQ_STREAM_DEADLINE_SECONDS", 25, 1, 60)
    wait_budget = _number("GROQ_RETRY_WAIT_SECONDS", 0.75, 0, 1.5)
    max_retries = int(_number("GROQ_MAX_RETRIES", 1, 0, 2))
    deadline, slept = started + budget, 0.0

    for retry in range(max_retries + 1):
        if not _network_slot.acquire(blocking=False):
            raise GroqUnavailable("The answer service is processing another request. Please retry shortly.")
        attempt_start = time.monotonic()
        stream = None
        status, headers, error, usage = None, {}, None, None
        first_token_sent = False
        try:
            remaining = max(0.01, deadline - time.monotonic())
            options = dict(kwargs, stream=True, timeout=httpx.Timeout(remaining, connect=min(2, remaining)))
            stream = client.chat.completions.create(**options)
            headers = dict(getattr(getattr(stream, "response", None), "headers", {}) or {})
            if hasattr(stream, "choices"):
                # Mocked non-streaming ChatCompletion fallback in tests
                content = (stream.choices[0].message.content or "") if stream.choices else ""
                if content:
                    record_stage("groq_ttft", (time.monotonic() - started) * 1000)
                    first_token_sent = True
                    yield content, None
                usage = getattr(stream, "usage", None)
                status = 200
                if usage is not None:
                    yield "", usage
                return
            for chunk in stream:
                if time.monotonic() >= deadline:
                    raise GroqUnavailable("The answer service took too long. Please try again shortly.")
                choices = getattr(chunk, "choices", None) or []
                if choices:
                    delta = getattr(choices[0], "delta", None)
                    content = getattr(delta, "content", None) if delta else None
                    if content:
                        if not first_token_sent:
                            record_stage("groq_ttft", (time.monotonic() - started) * 1000)
                            first_token_sent = True
                        yield content, None
                chunk_usage = getattr(chunk, "usage", None) or getattr(getattr(chunk, "x_groq", None), "usage", None)
                if chunk_usage is not None:
                    usage = chunk_usage
            status = 200
            if usage is not None:
                yield "", usage
            return
        except GeneratorExit:
            error = "client_disconnected"
            raise
        except Exception as exc:
            status = getattr(exc, "status_code", None)
            headers = dict(getattr(getattr(exc, "response", None), "headers", {}) or {})
            retry_after = retry_after_seconds(headers)
            error = type(exc).__name__
            if status == 429:
                cooldown = retry_after if retry_after is not None else 2.0
                _cooldown(api_key, model, cooldown)
            if first_token_sent:
                raise GroqUnavailable("Stream interrupted by upstream service. Please retry shortly.") from exc
            if status is None:
                if isinstance(exc, GroqUnavailable):
                    raise
                raise GroqUnavailable("The answer service could not be reached in time. Please retry shortly.") from exc
            if status != 429 and status < 500:
                raise
            delay = max(retry_after or 0, 0.15 * (2 ** retry) + random.uniform(0, 0.1))
            can_retry = (
                retry < max_retries
                and slept + delay <= wait_budget
                and time.monotonic() + delay + 0.1 < deadline
            )
            if not can_retry:
                if status == 429:
                    raise GroqUnavailable(
                        f"The answer service is temporarily rate-limited. Please try again in {math.ceil(cooldown)} seconds.",
                        cooldown, 429,
                    ) from None
                raise GroqUnavailable("The answer service is temporarily unavailable. Please retry shortly.") from None
            time.sleep(delay)
            slept += delay
        finally:
            if stream is not None:
                try:
                    stream.close()
                except Exception:
                    pass
            _network_slot.release()
            record_rate_limits(api_key, model, headers)
            logger.info("groq_attempt %s", json.dumps({
                "model": model, "stream": True, "status": status,
                "duration_ms": round((time.monotonic() - attempt_start) * 1000, 2),
                "retry_count": retry, "retry_after_seconds": retry_after_seconds(headers),
                "total_ms": round((time.monotonic() - started) * 1000, 2), "error_type": error,
                "rate_limits": {k: v for k, v in headers.items() if k.lower().startswith("x-ratelimit-")},
            }))


def _sleep_cancelable(seconds, cancel_event=None):
    end = time.monotonic() + max(0.0, seconds)
    while time.monotonic() < end:
        if cancel_event is not None and cancel_event.is_set():
            return False
        time.sleep(min(0.25, max(0.01, end - time.monotonic())))
    return True


def complete_with_schedule(
    client,
    *,
    fallback_models=None,
    wait_budget_s=None,
    min_tokens=450,
    cancel_event=None,
    **kwargs,
):
    """Run non-streaming completion with quota-aware cooldown waiting and bounded fallback."""
    api_key = str(getattr(client, "api_key", ""))
    primary_model = kwargs["model"]
    budget = _number("GROQ_QUEUE_WAIT_BUDGET_SECONDS", 45, 0, 120) if wait_budget_s is None else max(0.0, wait_budget_s)
    started = time.monotonic()
    tried_models = set()

    for step in range(4):
        if cancel_event is not None and cancel_event.is_set():
            raise GroqUnavailable("Request cancelled by user.", 1, 499)
        chosen, wait_s = select_scheduled_model(api_key, primary_model, fallback_models, min_tokens=min_tokens)
        if chosen in tried_models and wait_s <= 0.05:
            # All available models tried in this cycle; wait briefly if budget permits
            wait_s = 1.0
        remaining_budget = budget - (time.monotonic() - started)
        if wait_s > 0.05:
            if wait_s > remaining_budget:
                raise GroqUnavailable(
                    f"The answer service is currently at capacity. Please retry in {math.ceil(wait_s)} seconds.",
                    wait_s, 429,
                )
            if not _sleep_cancelable(wait_s + random.uniform(0.05, 0.25), cancel_event):
                raise GroqUnavailable("Request cancelled by user.", 1, 499)
        tried_models.add(chosen)
        call_kwargs = dict(kwargs, model=chosen)
        try:
            resp = complete(client, **call_kwargs)
            return resp, chosen
        except GroqUnavailable as exc:
            if exc.status_code != 429 or step >= 3:
                raise
            # 429 recorded cooldown; next iteration picks fallback or waits within budget
            continue
    raise GroqUnavailable("The answer service is temporarily busy. Please retry shortly.", 2, 429)


def stream_complete_with_schedule(
    client,
    *,
    fallback_models=None,
    wait_budget_s=None,
    min_tokens=450,
    status_cb=None,
    cancel_event=None,
    **kwargs,
):
    """Stream tokens with quota-aware cooldown waiting, model fallback, and zero buffering."""
    api_key = str(getattr(client, "api_key", ""))
    primary_model = kwargs["model"]
    budget = _number("GROQ_QUEUE_WAIT_BUDGET_SECONDS", 45, 0, 120) if wait_budget_s is None else max(0.0, wait_budget_s)
    started = time.monotonic()

    for step in range(6):
        if cancel_event is not None and cancel_event.is_set():
            raise GroqUnavailable("Request cancelled by user.", 1, 499)
        chosen, wait_s = select_scheduled_model(api_key, primary_model, fallback_models, min_tokens=min_tokens)
        remaining_budget = budget - (time.monotonic() - started)
        if wait_s > 0.05:
            if wait_s > remaining_budget:
                raise GroqUnavailable(
                    f"The answer service is currently at capacity. Please retry in {math.ceil(wait_s)} seconds.",
                    wait_s, 429,
                )
            if status_cb:
                status_cb({
                    "status": "cooldown_wait",
                    "detail": f"Waiting briefly for capacity ({math.ceil(wait_s)}s)...",
                    "wait_seconds": round(wait_s, 1),
                    "model": chosen,
                })
            if not _sleep_cancelable(wait_s + random.uniform(0.05, 0.25), cancel_event):
                raise GroqUnavailable("Request cancelled by user.", 1, 499)

        if status_cb:
            status_cb({"status": "generating", "detail": "Generating answer...", "model": chosen})

        call_kwargs = dict(kwargs, model=chosen)
        sent_any = False
        try:
            for tok, usage in stream_complete(client, **call_kwargs):
                if tok:
                    sent_any = True
                yield tok, usage, chosen
            return
        except GroqUnavailable as exc:
            if sent_any or exc.status_code != 429 or step >= 5:
                raise
            # 429 before first token: try fallback model or wait out cooldown in next step
            continue
    raise GroqUnavailable("The answer service is temporarily busy. Please retry shortly.", 2, 429)
