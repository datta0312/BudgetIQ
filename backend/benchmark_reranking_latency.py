"""Real, quota-free ONNX batch benchmark with fixed candidates and ranking checks."""
import argparse
import json
import os
from pathlib import Path
import statistics
import time


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    parser.add_argument("--queries", type=int, default=9)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["INFERENCE_BACKEND"] = "onnx"
    import numpy as np
    import local_onnx
    from services.vector_service import VectorService
    from runtime_resources import memory_snapshot
    dataset = json.loads(Path("data/evaluation_dataset.json").read_text(encoding="utf-8"))
    selected = dataset[::max(1, len(dataset) // args.queries)][:args.queries]
    cases = []
    for case in selected:
        chunks = VectorService.get_instance().similarity_search(
            case["question"], top_k=20, financial_year=case.get("financial_year"))["results"]
        pairs = [(case["question"], chunk["text"]) for chunk in chunks]
        reference = local_onnx.infer("reranking", pairs, 1)
        cases.append((case, chunks, pairs, reference))
    rows = []
    for repeat in range(args.repeats):
        # Rotate order so a particular batch size does not always run first.
        batches = (1, 2, 4)
        batches = batches[repeat % 3:] + batches[:repeat % 3]
        for batch in batches:
            for case, chunks, pairs, reference in cases:
                start = time.perf_counter()
                scores = local_onnx.infer("reranking", pairs, batch)
                seconds = time.perf_counter() - start
                rank = np.argsort(-scores, kind="stable")
                ref_rank = np.argsort(-reference, kind="stable")
                rows.append({"id": case["id"], "batch": batch, "repeat": repeat,
                             "candidates": len(chunks), "seconds": round(seconds, 5),
                             "max_score_delta": float(np.max(np.abs(scores-reference))),
                             "top6_equal": bool(np.array_equal(rank[:6], ref_rank[:6])),
                             "full_order_equal": bool(np.array_equal(rank, ref_rank))})
        print(json.dumps({"repeat_complete": repeat, "memory": memory_snapshot()}), flush=True)
    session = local_onnx._session("reranking")
    options = session.get_session_options()
    report = {"rows": rows, "memory": memory_snapshot(), "intra_threads": options.intra_op_num_threads,
              "inter_threads": options.inter_op_num_threads, "providers": session.get_providers(),
              "model": local_onnx.MODELS["reranking"], "summary": {}}
    for batch in (1, 2, 4):
        subset = [r for r in rows if r["batch"] == batch]
        report["summary"][str(batch)] = {
            "median_seconds": statistics.median(r["seconds"] for r in subset),
            "max_seconds": max(r["seconds"] for r in subset),
            "top6_matches": sum(r["top6_equal"] for r in subset),
            "full_order_matches": sum(r["full_order_equal"] for r in subset), "samples": len(subset)}
    Path(args.output).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report["summary"]), flush=True)


if __name__ == "__main__":
    main()
