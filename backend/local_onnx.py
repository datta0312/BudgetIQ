"""Torch-free inference for the existing, locally exported MiniLM models.

Keeps validated ONNX Runtime sessions cached across HTTP requests for low latency,
and releases them cleanly before isolated subprocess jobs. Model files are never downloaded here.
Export and compatibility validation are offline/build-time operations.
"""
import hashlib
import json
import os
from pathlib import Path
from typing import Any, Optional
import time
from runtime_resources import serialized_model_work
from perf_timing import record_stage, log_stage_event, elapsed_ms

ROOT = Path(__file__).resolve().parent
MODELS = {
    "embedding": "sentence-transformers/all-MiniLM-L6-v2",
    "reranking": "cross-encoder/ms-marco-MiniLM-L-6-v2",
}
_active = None
_sessions: dict[tuple[str, str], Any] = {}
_tokenizers = {}
_verified = set()


def resolve_inference_backend() -> str:
    """Resolve active inference backend ('onnx' or 'torch') without importing heavy libs.

    When validated ONNX compatibility exists (onnx_compatibility.json), defaults strictly
    to 'onnx' so production never silently falls back to PyTorch when models/ is unpacked
    or missing. Set INFERENCE_BACKEND=torch explicitly only for local Torch debugging/export.
    """
    explicit = os.getenv("INFERENCE_BACKEND", "").strip().lower()
    if explicit in ("onnx", "torch"):
        return explicit
    compat_path = ROOT / "onnx_compatibility.json"
    if compat_path.exists():
        try:
            report = json.loads(compat_path.read_text(encoding="utf-8"))
            if report.get("accepted", {}).get("fp32"):
                return "onnx"
        except Exception:
            return "onnx"
    return "torch"


def is_onnx_backend() -> bool:
    """Return True when serving should use the validated ONNX Runtime backend."""
    return resolve_inference_backend() == "onnx"


def allow_hf_runtime_download() -> bool:
    """Block runtime Hugging Face downloads unless explicitly opted in for local setup."""
    return os.getenv("ALLOW_HF_RUNTIME_DOWNLOAD", "false").strip().lower() in ("true", "1", "yes")


def check_onnx_assets(variant: Optional[str] = None) -> dict:
    """Inspect expected ONNX files on disk without importing ORT or numpy."""
    selected = variant or os.getenv("ONNX_VARIANT", "fp32")
    compat_path = ROOT / "onnx_compatibility.json"
    details = {"variant": selected, "compat_exists": compat_path.exists(), "models": {}, "ready": True, "missing": []}
    if not compat_path.exists():
        details["ready"] = False
        details["missing"].append(str(compat_path))
    for kind in MODELS:
        directory = model_dir(kind)
        expected = [
            directory / "tokenizer.json",
            directory / "onnx" / "manifest.json",
            directory / "onnx" / f"model_{selected}.onnx",
        ]
        missing_for_kind = [str(p) for p in expected if not p.exists()]
        details["models"][kind] = {"dir": str(directory), "ready": len(missing_for_kind) == 0, "missing": missing_for_kind}
        if missing_for_kind:
            details["ready"] = False
            details["missing"].extend(missing_for_kind)
    return details


def verify_onnx_model_ready(kind: str) -> None:
    """Raise an actionable error if required ONNX artifacts are missing on disk."""
    variant = os.getenv("ONNX_VARIANT", "fp32")
    if variant not in ("fp32", "int8"):
        raise RuntimeError("ONNX_VARIANT must be fp32 or int8")
    compat_path = ROOT / "onnx_compatibility.json"
    if not compat_path.exists():
        raise RuntimeError(
            f"ONNX compatibility report missing at '{compat_path}'. "
            "Run validate_onnx.py offline before deploying."
        )
    directory = model_dir(kind)
    manifest_path = directory / "onnx" / "manifest.json"
    tokenizer_path = directory / "tokenizer.json"
    model_path = directory / "onnx" / f"model_{variant}.onnx"
    missing = [str(p) for p in (manifest_path, tokenizer_path, model_path) if not p.exists()]
    if missing:
        raise RuntimeError(
            f"ONNX model files missing for '{kind}' ({', '.join(missing)}). "
            "Ensure Render Build Command runs 'pip install -r requirements-onnx.txt && python prepare_onnx_deployment.py' "
            "with Root Directory set to 'backend'. PyTorch/Hugging Face fallback is disabled."
        )
    report = json.loads(compat_path.read_text(encoding="utf-8"))
    if not report.get("accepted", {}).get(variant):
        raise RuntimeError(f"ONNX {variant} has not passed compatibility validation")


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def model_dir(kind):
    return ROOT / "models" / MODELS[kind]


@serialized_model_work
def release_session():
    global _active
    _active = None
    _sessions.clear()
    import gc
    gc.collect()
    # glibc can retain freed native buffers after a large request.
    if os.name == "posix":
        import ctypes
        try:
            ctypes.CDLL(None).malloc_trim(0)
        except AttributeError:
            pass


def _session(kind):
    global _active
    variant = os.getenv("ONNX_VARIANT", "fp32")
    t_chk = time.perf_counter()
    key = (kind, variant)
    already_loaded = key in _sessions
    if already_loaded:
        # Lightweight existence guard in case files or variant changed on disk
        compat_exists = (ROOT / "onnx_compatibility.json").exists()
        model_exists = (model_dir(kind) / "onnx" / f"model_{variant}.onnx").exists()
        if not (compat_exists and model_exists):
            _sessions.pop(key, None)
            already_loaded = False
    chk_stage = "onnx_embedding_session_check" if kind == "embedding" else "onnx_reranker_session_check"
    record_stage(chk_stage, elapsed_ms(t_chk), f"resident={str(already_loaded).lower()}")
    if already_loaded:
        session = _sessions[key]
        _active = (key, session)
        return session

    verify_onnx_model_ready(kind)
    t_load = time.perf_counter()
    keep_both = os.getenv("ONNX_KEEP_BOTH_SESSIONS", "true").strip().lower() in ("true", "1", "yes")
    if not keep_both:
        release_session()
    directory = model_dir(kind)
    manifest = json.loads((directory / "onnx" / "manifest.json").read_text())
    report = json.loads((ROOT / "onnx_compatibility.json").read_text())
    entry = manifest[variant]
    if report["manifests"][kind] != sha256(directory / "onnx" / "manifest.json"):
        raise RuntimeError("ONNX validation is stale; rerun compatibility checks")
    path = directory / "onnx" / entry["file"]
    if key not in _verified:
        for relative, digest in manifest["source_hashes"].items():
            # Original Torch weights are provenance, not serving inputs.
            if relative.endswith(".safetensors"):
                continue
            if sha256(directory / relative) != digest:
                raise RuntimeError(f"Model source changed: {relative}")
        if sha256(path) != entry["sha256"]:
            raise RuntimeError("ONNX artifact checksum mismatch")
        _verified.add(key)
    import onnxruntime as ort
    options = ort.SessionOptions()
    omp_threads = os.getenv("OMP_NUM_THREADS", "").strip()
    intra_threads = max(1, min(int(omp_threads), 4)) if omp_threads.isdigit() else max(1, min(os.cpu_count() or 1, 2))
    options.intra_op_num_threads = intra_threads
    options.inter_op_num_threads = 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.enable_cpu_mem_arena = False
    options.enable_mem_pattern = True
    # Enable operator fusion (Attention/LayerNorm/GELU) without full layout copies.
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_EXTENDED
    session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
    # ORT has deserialized the weights. Keeping a second copy in Linux's file
    # cache counts against the same container limit without helping inference.
    if hasattr(os, "posix_fadvise"):
        with path.open("rb") as source:
            os.posix_fadvise(source.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
    _sessions[key] = session
    _active = (key, session)
    load_stage = "embedding_model_load" if kind == "embedding" else "reranker_model_load"
    record_stage(load_stage, elapsed_ms(t_load), f"variant={variant}")
    return session


def tokenize(kind, texts):
    import numpy as np
    from tokenizers import Tokenizer
    if kind not in _tokenizers:
        tokenizer = Tokenizer.from_file(str(model_dir(kind) / "tokenizer.json"))
        tokenizer.enable_truncation(max_length=256 if kind == "embedding" else 512,
                                    strategy="longest_first", direction="right")
        tokenizer.enable_padding(direction="right", pad_id=0, pad_token="[PAD]")
        _tokenizers[kind] = tokenizer
    # SentenceTransformer's Transformer strips whitespace before tokenization.
    values = [str(t).strip() for t in texts] if kind == "embedding" else [
        (str(a).strip(), str(b).strip()) for a, b in texts]
    encoded = _tokenizers[kind].encode_batch(values)
    return {name: np.asarray([getattr(e, field) for e in encoded], dtype=np.int64)
            for name, field in (("input_ids", "ids"), ("attention_mask", "attention_mask"),
                                ("token_type_ids", "type_ids"))}


@serialized_model_work
def infer(kind, texts, batch_size=1):
    import numpy as np
    if not texts:
        return np.empty((0, 384), dtype=np.float32) if kind == "embedding" else np.empty(0)
    session = _session(kind)
    t_infer = time.perf_counter()
    step = max(1, min(batch_size, 8))
    if kind == "reranking" and len(texts) > 1 and step > 1:
        # Sort pairs by total char length so mini-batches have minimal [PAD] tokens, then restore order.
        order = sorted(range(len(texts)), key=lambda idx: len(str(texts[idx][0])) + len(str(texts[idx][1])))
        result = np.empty(len(texts), dtype=np.float32)
        for offset in range(0, len(order), step):
            batch_idx = order[offset:offset + step]
            inputs = tokenize(kind, [texts[i] for i in batch_idx])
            values = session.run(None, inputs)[0].reshape(-1)
            result[batch_idx] = values
    else:
        output = []
        for offset in range(0, len(texts), step):
            inputs = tokenize(kind, texts[offset:offset + step])
            values = session.run(None, inputs)[0]
            if kind == "embedding":
                # Original model: masked mean pooling followed by L2 normalization.
                mask = inputs["attention_mask"][..., None].astype(np.float32)
                pooled = (values * mask).sum(axis=1) / np.maximum(mask.sum(axis=1), 1e-9)
                values = pooled / np.maximum(np.linalg.norm(pooled, axis=1, keepdims=True), 1e-12)
            else:
                # Saved cross encoder explicitly uses Identity, not sigmoid.
                values = values.reshape(-1)
            output.append(values)
        result = np.concatenate(output)
    infer_stage = "embedding" if kind == "embedding" else "reranking_inference"
    record_stage(infer_stage, elapsed_ms(t_infer), f"items={len(texts)} batch_size={step}")
    return result


class Embeddings:
    def __call__(self, input):
        return list(infer("embedding", list(input), int(os.getenv("EMBEDDING_BATCH_SIZE", "1"))))

    def embed_query(self, input):
        return self(input)

    @staticmethod
    def name():
        # Preserve the stored collection's embedding-function identity/configuration.
        return "sentence_transformer"

    def get_config(self):
        return {"model_name": str(model_dir("embedding")), "device": "cpu",
                "normalize_embeddings": False, "kwargs": {}}


class CrossEncoder:
    def predict(self, pairs, batch_size=1, show_progress_bar=False):
        return infer("reranking", pairs, batch_size)
