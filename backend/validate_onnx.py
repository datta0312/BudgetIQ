"""Compare exports against current local PyTorch models on a copied corpus.

No vectors are inserted, updated, deleted, or re-embedded in either database.
Strict gates: FP32 numerical error, exact retrieved top-20 and reranked top-6 IDs.
INT8 is evaluated with the SAME gates; a failure prevents runtime selection.
"""
import json
import shutil
import tempfile
from pathlib import Path
import numpy as np
from local_onnx import ROOT, MODELS, model_dir, sha256, tokenize


def exported(kind, variant, texts):
    import onnxruntime as ort
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    options.enable_cpu_mem_arena = False
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
    session = ort.InferenceSession(str(model_dir(kind) / "onnx" / f"model_{variant}.onnx"), options)
    result = []
    for text in texts:
        inputs = tokenize(kind, [text])
        value = session.run(None, inputs)[0]
        if kind == "embedding":
            mask = inputs["attention_mask"][..., None].astype(np.float32)
            value = (value * mask).sum(1) / np.maximum(mask.sum(1), 1e-9)
            value /= np.maximum(np.linalg.norm(value, axis=1, keepdims=True), 1e-12)
        result.append(value.reshape(-1))
    return np.asarray(result)


def main():
    import torch
    torch.set_num_threads(1)
    import chromadb
    from sentence_transformers import SentenceTransformer, CrossEncoder
    from transformers import AutoTokenizer
    copy = Path(tempfile.mkdtemp(prefix="budgetiq-compat-")) / "chroma"
    shutil.copytree(ROOT / "data" / "chroma_db", copy)
    collection = chromadb.PersistentClient(path=str(copy)).get_collection("budgetiq_chunks", embedding_function=None)
    assert collection.count() == 2636
    dataset = json.loads((ROOT / "data" / "evaluation_dataset.json").read_text(encoding="utf-8"))
    cases = dataset["test_cases"] if isinstance(dataset, dict) else dataset
    questions = [c["question"] for c in cases]
    probes = questions + ["", "  capital expenditure\n", "₹ 1,00,000 crore — FY 2026–27", "बजट आवंटन", "budget " * 600]
    sample = collection.get(limit=32, include=["documents", "embeddings"])
    probes += sample["documents"]
    reference = SentenceTransformer(str(model_dir("embedding")), device="cpu")
    reference_embeddings = reference.encode(probes, batch_size=1, show_progress_bar=False)
    del reference
    reranker = CrossEncoder(str(model_dir("reranking")), max_length=512, device="cpu")
    candidates = []
    pairs = []
    for case, vector in zip(cases, reference_embeddings):
        params = {"query_embeddings": [vector.tolist()], "n_results": 20}
        if case.get("financial_year"):
            params["where"] = {"financial_year": case["financial_year"]}
        result = collection.query(**params)
        candidates.append(result)
        pairs.extend((case["question"], t.strip()) for t in result["documents"][0])
    pairs += [("budget " * 400, "expenditure " * 600), ("", ""), ("  question  ", "  answer  ")]
    ref_scores = np.asarray(reranker.predict(pairs, batch_size=1, show_progress_bar=False))
    del reranker
    report = {"records": collection.count(), "queries": len(cases), "embedding_probes": len(probes),
              "reranking_pairs": len(pairs), "collection_configuration": collection.configuration_json,
              "manifests": {k: sha256(model_dir(k) / "onnx" / "manifest.json") for k in MODELS},
              "accepted": {}, "variants": {}}
    for variant in ("fp32", "int8"):
        embeddings = exported("embedding", variant, probes)
        scores = exported("reranking", variant, pairs).reshape(-1)
        token_checks = {}
        for kind, texts in (("embedding", probes), ("reranking", pairs)):
            tok = AutoTokenizer.from_pretrained(str(model_dir(kind)), local_files_only=True)
            matches = True
            for text in texts:
                args = ([text.strip()],) if kind == "embedding" else tuple([t.strip()] for t in text)
                expected = tok(*args, truncation="longest_first", max_length=256 if kind == "embedding" else 512,
                               padding=True, return_tensors="np")
                actual = tokenize(kind, [text])
                matches &= all(np.array_equal(actual[k], expected[k]) for k in actual)
            token_checks[kind] = bool(matches)
        retrieval_matches = 0
        ranking_matches = 0
        cursor = 0
        for case, vector, original in zip(cases, embeddings, candidates):
            params = {"query_embeddings": [vector.tolist()], "n_results": 20}
            if case.get("financial_year"):
                params["where"] = {"financial_year": case["financial_year"]}
            result = collection.query(**params)
            retrieval_matches += result["ids"] == original["ids"]
            count = len(original["ids"][0])
            before = np.argsort(-ref_scores[cursor:cursor+count], kind="stable")[:6]
            after = np.argsort(-scores[cursor:cursor+count], kind="stable")[:6]
            ranking_matches += bool(np.array_equal(before, after))
            cursor += count
        error = float(np.max(np.abs(reference_embeddings - embeddings)))
        score_error = float(np.max(np.abs(ref_scores - scores)))
        report["variants"][variant] = {"embedding_max_abs_error": error,
            "embedding_min_cosine": float(np.min(np.sum(reference_embeddings * embeddings, axis=1))),
            "reranking_max_abs_error": score_error, "tokenizer_exact": token_checks,
            "retrieval_top20_exact": retrieval_matches, "reranking_top6_exact": ranking_matches}
        report["accepted"][variant] = (error < 1e-4 and score_error < 1e-3 and
            all(token_checks.values()) and retrieval_matches == len(cases) and ranking_matches == len(cases))
        print(variant, report["variants"][variant], flush=True)
    (ROOT / "onnx_compatibility.json").write_text(json.dumps(report, indent=2))
    if not report["accepted"]["fp32"]:
        raise SystemExit("FP32 failed: do not switch inference")


if __name__ == "__main__":
    main()
