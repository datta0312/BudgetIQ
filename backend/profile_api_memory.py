"""Actual ASGI request paths with real local inference; optional live Groq.

Run ONLY against a disposable data copy. Linux cgroup peak includes native memory
and page cache. Use a fresh container for a reliable lifetime peak.
"""
import argparse
import contextlib
import json
import os
from pathlib import Path
import threading
import time
from unittest.mock import patch, MagicMock
from concurrent.futures import ThreadPoolExecutor
from runtime_resources import memory_snapshot


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--output", default="/results/api_memory.json")
    args = parser.parse_args()
    os.environ.setdefault("REDIS_URL", "")
    import main as api
    from fastapi.testclient import TestClient
    rows = []
    stage = ["startup"]
    stop = threading.Event()
    peaks = {}

    def sampler():
        while not stop.wait(0.01):
            snapshot = memory_snapshot()
            record = peaks.setdefault(stage[0], {})
            for key, value in snapshot.items():
                record[key] = max(record.get(key, 0), value)

    thread = threading.Thread(target=sampler, daemon=True)
    thread.start()
    # Retain the real SDK's JSON/base64 serialization cost in offline tests.
    import httpx
    from groq import Groq
    def mock_transport(request):
        return httpx.Response(200, json={"id": "memory-audit", "object": "chat.completion",
            "created": 0, "model": "memory-audit", "choices": [{"index": 0,
            "message": {"role": "assistant", "content": "The supplied budget context describes capital expenditure."},
            "finish_reason": "stop"}]})
    mock_client = None if args.live else Groq(api_key="memory-audit", http_client=httpx.Client(transport=httpx.MockTransport(mock_transport)))
    manager = contextlib.nullcontext() if args.live else patch("groq.Groq", return_value=mock_client)
    with manager, TestClient(api.app) as client:
        def request(name, method, url, **kwargs):
            stage[0] = name
            start = time.monotonic()
            response = getattr(client, method)(url, **kwargs)
            time.sleep(0.05)
            rows.append({"stage": name, "status": response.status_code,
                         "seconds": round(time.monotonic() - start, 3),
                         "memory": memory_snapshot(), "sampled_peak": dict(peaks.get(name, {}))})
            print(json.dumps(rows[-1]), flush=True)
            if response.status_code != 200:
                print(response.text[:500], flush=True)
            return response

        request("idle", "get", "/health")
        request("chroma", "get", "/vector-store/stats")
        request("retrieval", "post", "/vector-store/search", json={"question": "capital expenditure", "top_k": 20, "financial_year": "2026-27"})
        response = request("text_rag", "post", "/chat", json={"question": "What is capital expenditure in Budget 2026-27?", "financial_year": "2026-27"})
        if response.status_code == 200:
            assert response.json().get("reranking_metrics", {}).get("model_ready"), response.json()
        request("cache_hit", "post", "/chat", json={"question": "What is capital expenditure in Budget 2026-27?", "financial_year": "2026-27"})
        for i in range(2):
            request(f"repeated_rag_{i}", "post", "/chat", json={"question": f"Explain infrastructure expenditure {i}", "financial_year": "2026-27"})
        images = list((Path(__file__).parent / "data" / "image_uploads").glob("*.png"))
        if images:
            raw = images[0].read_bytes()
            response = request("image_upload", "post", "/chat/upload-image", files={"file": ("sample.png", raw, "image/png")})
            if response.status_code == 200:
                image = response.json()
                payload = {"question": "Describe the figures in this image", "conversation_id": image["conversation_id"],
                           "session_token": image["session_token"], "image_id": image["image_id"]}
                request("vision", "post", "/chat", json=payload)
                payload["question"] = "Explain that in more detail"
                request("vision_followup", "post", "/chat", json=payload)
        if not args.live:
            # Exercise the byte limit as well as the maximum accepted dimensions.
            import io
            from PIL import Image
            buffer = io.BytesIO()
            Image.new("RGB", (2048, 2048), "white").save(buffer, format="PNG")
            maximum = buffer.getvalue().ljust(api.VisionConfig.MAX_IMAGE_SIZE_BYTES, b"\0")
            response = request("maximum_image_upload", "post", "/chat/upload-image",
                               files={"file": ("maximum.png", maximum, "image/png")})
            del maximum, buffer
            if response.status_code == 200:
                image = response.json()
                del response
                request("maximum_image_vision", "post", "/chat", json={"question": "Describe the image",
                    "conversation_id": image["conversation_id"], "session_token": image["session_token"]})
        request("evaluation", "post", "/evaluations/run", json={"sample_size": 2, "mock_chat_generation": not args.live, "use_llm_evaluator": False})
        pdfs = list((Path(__file__).parent / "data" / "documents").glob("*.pdf"))
        if pdfs:
            request("pdf", "post", "/documents/extract", json={"filename": pdfs[0].name, "document_id": "memory-audit-copy"})
        stage[0] = "concurrency"
        with ThreadPoolExecutor(max_workers=4) as pool:
            statuses = list(pool.map(lambda i: client.post("/chat", json={"question": f"What is revenue expenditure? {i}"}).status_code, range(4)))
        rows.append({"stage": "concurrency", "statuses": statuses, "memory": memory_snapshot(), "sampled_peak": peaks.get("concurrency", {})})
        print(json.dumps(rows[-1]), flush=True)
        request("warm_idle", "get", "/health")
    stop.set()
    thread.join()
    import sys
    report = {"live_groq": args.live, "platform": sys.platform, "backend": os.getenv("INFERENCE_BACKEND", "torch"),
              "rows": rows, "torch_imported": "torch" in sys.modules,
              "sentence_transformers_imported": "sentence_transformers" in sys.modules}
    Path(args.output).write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
