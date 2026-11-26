"""Measure real local-model memory using a COPY of the existing vector database.

Run: python profile_memory.py [--full] [--tests]
No live Groq calls. Temp copies are retained because native DB handles stay open.
RSS on Windows is not equivalent to Linux cgroup memory; repeat on Render.
"""
import argparse
import asyncio
import importlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import unittest

from runtime_resources import memory_snapshot


def measure(stage):
    print(json.dumps({"stage": stage, **memory_snapshot()}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--tests", action="store_true")
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    source = root / "data"
    sandbox = Path(tempfile.mkdtemp(prefix="budgetiq-memory-"))
    print(f"Isolated data copy: {sandbox}", flush=True)
    shutil.copytree(source, sandbox / "data")
    os.environ["CHROMA_DB_DIR"] = str(sandbox / "data" / "chroma_db")
    os.environ["BUDGETIQ_DATA_DIR"] = str(sandbox / "data")
    measure("before_app_import")
    import main as api
    measure("app_import")
    asyncio.run(api.validate_persistent_storage())
    print(asyncio.run(api.get_health()), flush=True)
    measure("startup_and_health")
    assert "torch" not in sys.modules
    assert "sentence_transformers" not in sys.modules
    assert "chromadb" not in sys.modules
    assert "evaluation.evaluation_runner" not in sys.modules
    if not (args.full or args.tests):
        return
    # Redirect every file-backed subsystem before any tests or evaluation run.
    for name in (
        "document_processing.document_registry", "document_processing.manifest_manager",
        "document_processing.chunk_text", "services.vector_service",
        "evaluation.evaluation_dataset", "evaluation.evaluation_runner",
    ):
        module = importlib.import_module(name)
        for attr, value in list(vars(module).items()):
            if isinstance(value, Path) and value.is_relative_to(source):
                setattr(module, attr, sandbox / "data" / value.relative_to(source))
    api.VisionConfig.UPLOAD_DIR = sandbox / "data" / "image_uploads"
    from services.vector_service import VectorService
    vs = VectorService.get_instance()
    if args.full:
        print(vs.get_stats(), flush=True)
        measure("chroma_stats_no_embedding")
        found = vs.similarity_search("capital expenditure", top_k=20, financial_year="2026-27")
        assert found["results"] and all(c["financial_year"] == "2026-27" for c in found["results"])
        measure("embedding_and_search")
        from reranking.reranker import get_reranker_instance
        reranker = get_reranker_instance()
        ranked, metrics = reranker.rerank("capital expenditure", found["results"])
        assert metrics["model_ready"] and not metrics["error"], metrics
        measure("reranking_20_candidates")
        from evaluation.evaluation_metrics import EvaluationMetricsCalculator
        calc = EvaluationMetricsCalculator()
        assert calc.get_embedding_function() is vs.get_embedding_function()
        calc.calculate_answer_relevancy("capital expenditure", ranked[0]["text"])
        measure("native_evaluation_shared_model")
        for _ in range(3):
            reranker.rerank("capital expenditure", vs.similarity_search("capital expenditure", top_k=20)["results"])
        measure("repeated_retrieval_and_reranking")
    if args.tests:
        suite = unittest.defaultTestLoader.discover(str(root / "tests"), pattern="test_*.py")
        result = unittest.TextTestRunner(verbosity=2).run(suite)
        measure("after_tests")
        if not result.wasSuccessful():
            raise SystemExit(1)


if __name__ == "__main__":
    main()
