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
