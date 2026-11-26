"""Host-side live HTTP audit; sampler runs inside the named Linux container.

Usage: python profile_http_memory.py --container budgetiq-live-api --directory backups/linux_audit
The sampler's small overhead is included in cgroup memory (conservative).
"""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time


def sample():
    root = Path("/results")
    peaks = {}
    while not (root / "live_stop").exists():
        try:
            stage = (root / "live_stage").read_text().strip()
            status = dict(line.split(":", 1) for line in Path("/proc/1/status").read_text().splitlines() if ":" in line)
            measurements = {"rss_mib": int(status["VmRSS"].split()[0]) / 1024,
                            "container_mib": int(Path("/sys/fs/cgroup/memory.current").read_text()) / 1048576,
                            "container_peak_mib": int(Path("/sys/fs/cgroup/memory.peak").read_text()) / 1048576}
            entry = peaks.setdefault(stage, {})
            for key, value in measurements.items():
                entry[key] = round(max(entry.get(key, 0), value), 2)
            (root / "live_peaks.json").write_text(json.dumps(peaks, indent=2))
        except (OSError, KeyError, ValueError):
            pass
        time.sleep(0.02)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample", action="store_true")
    parser.add_argument("--container", default="budgetiq-live-api")
    parser.add_argument("--directory", default="backups/linux_audit")
    args = parser.parse_args()
    if args.sample:
        return sample()
    import httpx
    root = Path(args.directory)
    (root / "live_stage").write_text("idle")
    if (root / "live_stop").exists():
        raise RuntimeError("Use a fresh results directory for each live audit")
    sampler = subprocess.Popen(["docker", "exec", args.container, "python", "/app/profile_http_memory.py", "--sample"])
    records = []
    try:
        with httpx.Client(base_url="http://127.0.0.1:8765", timeout=180) as client:
            def request(stage, method, path, **kwargs):
                (root / "live_stage").write_text(stage)
                time.sleep(0.1)
                start = time.monotonic()
                response = client.request(method, path, **kwargs)
                records.append({"stage": stage, "status": response.status_code, "seconds": round(time.monotonic()-start, 3)})
                if response.status_code != 200:
                    records[-1]["detail"] = response.text[:500]
                print(json.dumps(records[-1]), flush=True)
                return response
            request("idle", "GET", "/health")
            response = request("text_rag", "POST", "/chat", json={"question": "Which article requires the Annual Financial Statement?", "financial_year": "2026-27"})
            if response.status_code == 200:
                records[-1]["reranking_ready"] = response.json()["reranking_metrics"]["model_ready"]
                records[-1]["sources"] = len(response.json()["sources"])
            request("cached_text", "POST", "/chat", json={"question": "Which article requires the Annual Financial Statement?", "financial_year": "2026-27"})
            image = next((Path("data") / "image_uploads").glob("*.png"))
            response = request("image_upload", "POST", "/chat/upload-image", files={"file": ("audit.png", image.read_bytes(), "image/png")})
            if response.status_code == 200:
                context = response.json()
                payload = {"conversation_id": context["conversation_id"], "session_token": context["session_token"], "question": "Describe this image briefly."}
                request("vision", "POST", "/chat", json=payload)
                payload["question"] = "What details support that description?"
                request("vision_followup", "POST", "/chat", json=payload)
            request("evaluation", "POST", "/evaluations/run", json={"sample_size": 2, "mock_chat_generation": True})
            pdf = next((Path("data") / "documents").glob("*.pdf"))
            request("pdf", "POST", "/documents/extract", json={"filename": pdf.name, "document_id": "live-audit-copy"})
            request("warm_idle", "GET", "/health")
            time.sleep(1)
    finally:
        (root / "live_stop").touch()
        sampler.wait(timeout=15)
        (root / "live_http.json").write_text(json.dumps(records, indent=2))


if __name__ == "__main__":
    main()
