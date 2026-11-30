"""On-demand local subprocesses, not another service or worker pool."""
import gc
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile


def enabled():
    from local_onnx import is_onnx_backend
    return is_onnx_backend() and os.getenv("BUDGETIQ_JOB_CHILD") != "1"


def release_parent_resources():
    """Free resident ONNX, ChromaDB, and cross-encoder memory in the parent before forking/spawning."""
    from local_onnx import release_session
    release_session()
    if "services.vector_service" in sys.modules:
        vs_mod = sys.modules["services.vector_service"]
        if getattr(vs_mod.VectorService, "_instance", None) is not None:
            vs_mod.VectorService.get_instance().release_resources()
    if "reranking.reranker" in sys.modules:
        rr_mod = sys.modules["reranking.reranker"]
        rr_mod.CrossEncoderReranker.release_resources()
    gc.collect()
    if os.name == "posix":
        import ctypes
        try:
            ctypes.CDLL(None).malloc_trim(0)
        except AttributeError:
            pass


def run(module, function, kwargs):
    release_parent_resources()
    with tempfile.TemporaryDirectory(prefix="budgetiq-job-") as directory:
        request = Path(directory) / "request.json"
        response = Path(directory) / "response.json"
        request.write_text(json.dumps({"module": module, "function": function, "kwargs": kwargs}, default=str))
        # The interactive process retains both sessions between chats. Isolated
        # batch jobs instead swap sessions: parent + child native allocations
        # otherwise leave too little headroom in the shared 512 MiB cgroup.
        env = dict(os.environ, BUDGETIQ_JOB_CHILD="1", ONNX_KEEP_BOTH_SESSIONS="false")
        backend_dir = Path(__file__).resolve().parent
        timeout_secs = max(30, min(int(os.getenv("LOCAL_JOB_TIMEOUT_SECONDS", "180")), 300))
        try:
            process = subprocess.run(
                [sys.executable, str(Path(__file__).resolve()), str(request), str(response)],
                cwd=str(backend_dir),
                env=env,
                timeout=timeout_secs,
                stdout=subprocess.DEVNULL,
            )
        except subprocess.TimeoutExpired as te:
            raise RuntimeError(f"Local job '{module}.{function}' timed out after {timeout_secs}s") from te
        if not response.exists():
            raise RuntimeError(f"Local job failed (exit {process.returncode}); check memory and server logs")
        result = json.loads(response.read_text())
        if "error" in result:
            from fastapi import HTTPException
            raise HTTPException(status_code=result.get("status", 500), detail=result["error"])
        return result["result"]


if __name__ == "__main__":
    import asyncio
    import importlib
    request = json.loads(Path(sys.argv[1]).read_text())
    allowed = {("evaluation.evaluation_runner", "run_evaluation_job"): None,
               ("evaluation.evaluation_runner", "run_single_evaluation_job"): None,
               ("document_processing.extract_text", "extract_text_from_pdf"): None}
    key = (request["module"], request["function"])
    try:
        schema = allowed[key]
        kwargs = request["kwargs"]
        if schema:
            kwargs["payload"] = getattr(importlib.import_module("schemas"), schema)(**kwargs["payload"])
        result = getattr(importlib.import_module(key[0]), key[1])(**kwargs)
        if asyncio.iscoroutine(result):
            result = asyncio.run(result)
        payload = {"result": result}
    except LookupError as le:
        payload = {"error": str(le), "status": 404}
    except ValueError as ve:
        payload = {"error": str(ve), "status": 400}
    except Exception as exc:
        payload = {"error": str(getattr(exc, "detail", exc)), "status": getattr(exc, "status_code", 500)}
    Path(sys.argv[2]).write_text(json.dumps(payload, default=str))
