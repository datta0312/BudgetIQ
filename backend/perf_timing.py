"""Lightweight per-request latency instrumentation using contextvars.

Emits structured [PERF] log lines without leaking secrets, prompts, or image payloads.
"""
import contextvars
import logging
import secrets
import time
from typing import Dict, Optional

perf_logger = logging.getLogger("budgetiq.perf")

_request_id_var: contextvars.ContextVar[Optional[str]] = contextvars.ContextVar("budgetiq_request_id", default=None)
_timings_var: contextvars.ContextVar[Optional[Dict[str, float]]] = contextvars.ContextVar("budgetiq_perf_timings", default=None)


def start_perf_request(request_id: Optional[str] = None) -> tuple[str, Dict[str, float], tuple]:
    """Initialize request-scoped request_id and stage timings map."""
    rid = request_id or secrets.token_hex(6)
    timings: Dict[str, float] = {}
    tok_id = _request_id_var.set(rid)
    tok_map = _timings_var.set(timings)
    return rid, timings, (tok_id, tok_map)


def finish_perf_request(tokens: tuple) -> None:
    """Restore previous contextvar state cleanly (safe across AnyIO streaming task contexts)."""
    tok_id, tok_map = tokens
    try:
        _request_id_var.reset(tok_id)
    except ValueError:
        _request_id_var.set(None)
    try:
        _timings_var.reset(tok_map)
    except ValueError:
        _timings_var.set(None)


def get_request_id() -> str:
    return _request_id_var.get() or "no-req"


def get_timings() -> Optional[Dict[str, float]]:
    return _timings_var.get()


def record_stage(stage: str, duration_ms: float, extra: str = "") -> float:
    """Log and store a measured stage duration in milliseconds."""
    rounded = round(float(duration_ms), 2)
    timings = _timings_var.get()
    if timings is not None:
        timings[stage] = rounded
    suffix = f" {extra}" if extra else ""
    perf_logger.info("[PERF] request_id=%s stage=%s duration_ms=%.2f%s", get_request_id(), stage, rounded, suffix)
    return rounded


def log_stage_event(stage: str, extra: str = "") -> None:
    """Emit a milestone [PERF] log line without duration."""
    suffix = f" {extra}" if extra else ""
    perf_logger.info("[PERF] request_id=%s stage=%s%s", get_request_id(), stage, suffix)


def elapsed_ms(t0: float) -> float:
    return (time.perf_counter() - t0) * 1000.0
