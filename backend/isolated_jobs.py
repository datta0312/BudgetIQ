"""On-demand local subprocesses, not another service or worker pool."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile


def enabled():
    from local_onnx import is_onnx_backend
    return is_onnx_backend() and os.getenv("BUDGETIQ_JOB_CHILD") != "1"


def run(module, function, kwargs):
    from local_onnx import release_session
    release_session()
    with tempfile.TemporaryDirectory(prefix="budgetiq-job-") as directory:
        request = Path(directory) / "request.json"
        response = Path(directory) / "response.json"
        request.write_text(json.dumps({"module": module, "function": function, "kwargs": kwargs}, default=str))
        env = dict(os.environ, BUDGETIQ_JOB_CHILD="1")
        process = subprocess.run([sys.executable, str(Path(__file__).resolve()), str(request), str(response)],
                                 env=env, timeout=int(os.getenv("LOCAL_JOB_TIMEOUT_SECONDS", "300")),
                                 stdout=subprocess.DEVNULL)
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
    allowed = {("main", "post_run_evaluation"): "EvaluationRunRequest",
               ("main", "post_evaluate_single"): "EvaluationSingleRequest",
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
    except Exception as exc:
        payload = {"error": str(getattr(exc, "detail", exc)), "status": getattr(exc, "status_code", 500)}
    Path(sys.argv[2]).write_text(json.dumps(payload, default=str))
