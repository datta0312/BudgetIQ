"""Torch-free inference for the existing, locally exported MiniLM models.

Only one ORT session is resident at a time. Model files are never downloaded here.
Export and compatibility validation are offline/build-time operations.
"""
import hashlib
import json
import os
from pathlib import Path
from runtime_resources import serialized_model_work

ROOT = Path(__file__).resolve().parent
MODELS = {
    "embedding": "sentence-transformers/all-MiniLM-L6-v2",
    "reranking": "cross-encoder/ms-marco-MiniLM-L-6-v2",
}
_active = None
_tokenizers = {}
_verified = set()


def resolve_inference_backend() -> str:
    """Resolve active inference backend ('onnx' or 'torch') without importing heavy libs."""
    explicit = os.getenv("INFERENCE_BACKEND", "").strip().lower()
    if explicit in ("onnx", "torch"):
        return explicit
    compat_path = ROOT / "onnx_compatibility.json"
    if compat_path.exists():
        try:
            report = json.loads(compat_path.read_text(encoding="utf-8"))
            if report.get("accepted", {}).get("fp32") and all(
                (model_dir(kind) / "onnx" / "model_fp32.onnx").exists() for kind in MODELS
            ):
                return "onnx"
        except Exception:
            pass
    return "torch"


def is_onnx_backend() -> bool:
    """Return True when serving should use the validated ONNX Runtime backend."""
    return resolve_inference_backend() == "onnx"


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
    if variant not in ("fp32", "int8"):
        raise RuntimeError("ONNX_VARIANT must be fp32 or int8")
    key = (kind, variant)
    if _active is not None and _active[0] == key:
        return _active[1]
    release_session()
    directory = model_dir(kind)
    manifest = json.loads((directory / "onnx" / "manifest.json").read_text())
    report = json.loads((ROOT / "onnx_compatibility.json").read_text())
    entry = manifest[variant]
    if not report.get("accepted", {}).get(variant):
        raise RuntimeError(f"ONNX {variant} has not passed compatibility validation")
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
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.enable_cpu_mem_arena = False
    options.enable_mem_pattern = False
    # Avoid transformer graph rewriting allocating a second packed weight copy.
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
    session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
    # ORT has deserialized the weights. Keeping a second copy in Linux's file
    # cache counts against the same container limit without helping inference.
    if hasattr(os, "posix_fadvise"):
        with path.open("rb") as source:
            os.posix_fadvise(source.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
    _active = (key, session)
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
    output = []
    for offset in range(0, len(texts), max(1, min(batch_size, 8))):
        inputs = tokenize(kind, texts[offset:offset + max(1, min(batch_size, 8))])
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
    return np.concatenate(output)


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
