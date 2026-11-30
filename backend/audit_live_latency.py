"""Real Linux/ASGI latency and cgroup audit. Never substitutes model responses.

Run in a fresh 512 MiB container against a disposable corpus copy.
The output includes answers for review, but never credentials or session tokens.
"""
import argparse
import json
import logging
import os
from pathlib import Path
import sys
import time

sys.path.insert(0, "/app")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    parser.add_argument("--features", action="store_true")
    parser.add_argument("--pace", type=float, default=0)
    parser.add_argument("--burst", action="store_true", help="Up to eight distinct questions; stop after a real 429")
    args = parser.parse_args()
    import httpx
    from fastapi.testclient import TestClient
    import main as api
    import local_onnx
    from runtime_resources import memory_snapshot
    from services.chat_service import get_groq_config

    rows, http_events, perf_events = [], [], []
    current_stage = ["startup"]
    original_send = httpx.Client.send

    def observed_send(self, request, *a, **kw):
        if request.url.host != "api.groq.com":
            return original_send(self, request, *a, **kw)
        started = time.perf_counter()
        event = {"stage": current_stage[0]}
        try:
            response = original_send(self, request, *a, **kw)
            event.update(status=response.status_code, headers={
                k: v for k, v in response.headers.items()
                if k.startswith("x-ratelimit-") or k == "retry-after"})
            return response
        except Exception as exc:
            event["error_type"] = type(exc).__name__
            raise
        finally:
            event["headers_seconds"] = round(time.perf_counter() - started, 4)
            http_events.append(event)
            print(json.dumps({"groq_http": event}), flush=True)

    class PerfCapture(logging.Handler):
        def emit(self, record):
            if record.name in ("budgetiq.perf", "budgetiq.groq"):
                perf_events.append({"stage": current_stage[0], "message": record.getMessage()})

    logging.getLogger("budgetiq.perf").addHandler(PerfCapture())
    logging.getLogger("budgetiq.groq").addHandler(PerfCapture())
    httpx.Client.send = observed_send
    report = {"platform": sys.platform, "live_groq": True,
              "model": get_groq_config()[1], "rows": rows,
              "http_events": http_events, "perf_events": perf_events}

    def save():
        report["memory"] = memory_snapshot()
        report["torch_imported"] = "torch" in sys.modules
        Path(args.output).write_text(json.dumps(report, indent=2), encoding="utf-8")

    try:
        with TestClient(api.app) as client:
            def request(name, method, url, **kwargs):
                current_stage[0] = name
                start = time.perf_counter()
                response = client.request(method, url, **kwargs)
                seconds = time.perf_counter() - start
                payload = response.json()
                row = {"stage": name, "status": response.status_code,
                       "seconds": round(seconds, 4), "memory": memory_snapshot(),
                       "resident_sessions": [list(key) for key in local_onnx._sessions],
                       "session_ids": {key[0]: id(value) for key, value in local_onnx._sessions.items()},
                       "retry_after": response.headers.get("retry-after")}
                if url == "/chat" and response.status_code == 200:
                    row.update(answer=payload.get("answer"), sources=payload.get("sources"),
                               cached=payload.get("cached"), reranking_metrics=payload.get("reranking_metrics"))
                elif url == "/evaluations/run":
                    row["evaluation"] = payload
                elif response.status_code != 200:
                    row["detail"] = payload.get("detail")
                rows.append(row)
                save()
                print(json.dumps({k: v for k, v in row.items() if k not in ("answer", "sources", "evaluation")}), flush=True)
                return response

            request("health", "GET", "/health")
            questions = [
                "What is capital expenditure in Budget 2026-27?",
                "Which article requires the Annual Financial Statement?",
                "What is the fiscal deficit target in Budget 2026-27?",
            ]
            if args.burst:
                questions += [
                    "How does the 2026-27 Budget support infrastructure investment?",
                    "What revenue receipts are expected in Budget 2026-27?",
                    "How are states supported in Budget 2026-27?",
                    "What does Budget 2026-27 say about agriculture?",
                    "What tax proposals are discussed in Budget 2026-27?",
                ]
            for i, question in enumerate(questions):
                payload = {"question": question, "financial_year": "2026-27"}
                response = request("cold_rag" if i == 0 else f"warm_rag_{i}", "POST", "/chat", json=payload)
                if response.status_code == 200:
                    for repeat in range(3):
                        request(f"cache_{i}_{repeat}", "POST", "/chat", json=payload)
                if args.pace and i < len(questions) - 1:
                    time.sleep(args.pace)
                if args.burst and any(event.get("status") == 429 for event in http_events):
                    # Do not keep spending quota after the condition is observed.
                    request("rate_limit_followup", "POST", "/chat", json={
                        "question": "Explain the revenue deficit in Budget 2026-27.", "financial_year": "2026-27"})
                    break
            if args.features:
                # Pace distinct expensive features, not individual measured requests.
                time.sleep(65)
                image = next(iter(sorted(Path("/app/data/image_uploads").glob("*.png"))), None)
                if image:
                    response = request("image_upload", "POST", "/chat/upload-image",
                                       files={"file": (image.name, image.read_bytes(), "image/png")})
                    if response.status_code == 200:
                        context = response.json()
                        payload = {key: context[key] for key in ("conversation_id", "image_id", "session_token")}
                        payload["question"] = "Describe the figures visible in this image."
                        request("image_qa", "POST", "/chat", json=payload)
                        time.sleep(65)
                        payload["question"] = "Which visible details support that description?"
                        request("image_followup", "POST", "/chat", json=payload)
                else:
                    rows.append({"stage": "image_qa", "status": "missing_fixture"})
                time.sleep(65)
                request("evaluation", "POST", "/evaluations/run", json={"sample_size": 2,
                        "mock_chat_generation": False, "use_llm_evaluator": False})
                pdf = next(iter(sorted(Path("/app/data/documents").glob("*.pdf"))), None)
                if pdf:
                    request("pdf_extraction", "POST", "/documents/extract",
                            json={"filename": pdf.name, "document_id": "latency-audit-copy"})
                else:
                    rows.append({"stage": "pdf_extraction", "status": "missing_fixture"})
                request("final_health", "GET", "/health")
    finally:
        save()
        httpx.Client.send = original_send


if __name__ == "__main__":
    main()
