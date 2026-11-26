"""Export the exact local weights; never fetch a replacement revision or touch Chroma."""
import json
from pathlib import Path
from local_onnx import MODELS, model_dir, sha256


def main():
    import torch
    from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer
    from onnxruntime.quantization import quantize_dynamic, QuantType
    torch.set_num_threads(1)
    for kind in MODELS:
        source = model_dir(kind)
        output = source / "onnx"
        output.mkdir(exist_ok=True)
        hashes = {str(p.relative_to(source)).replace("\\", "/"): sha256(p)
                  for p in source.rglob("*") if p.is_file() and "onnx" not in p.parts}
        cls = AutoModel if kind == "embedding" else AutoModelForSequenceClassification
        model = cls.from_pretrained(str(source), local_files_only=True, attn_implementation="eager").eval()
        tokenizer = AutoTokenizer.from_pretrained(str(source), local_files_only=True)
        inputs = tokenizer(["budget expenditure"], return_tensors="pt")

        class Wrapper(torch.nn.Module):
            def __init__(self, wrapped):
                super().__init__()
                self.wrapped = wrapped

            def forward(self, input_ids, attention_mask, token_type_ids):
                return self.wrapped(input_ids=input_ids, attention_mask=attention_mask,
                                    token_type_ids=token_type_ids, return_dict=False)[0]

        path = output / "model_fp32.onnx"
        torch.onnx.export(Wrapper(model), tuple(inputs[k] for k in
                          ("input_ids", "attention_mask", "token_type_ids")), str(path),
                          input_names=["input_ids", "attention_mask", "token_type_ids"],
                          output_names=["output"], opset_version=17, dynamo=False,
                          dynamic_axes={k: {0: "batch", 1: "sequence"} for k in
                                        ("input_ids", "attention_mask", "token_type_ids", "output")})
        quantized = output / "model_int8.onnx"
        quantize_dynamic(str(path), str(quantized), weight_type=QuantType.QInt8,
                         per_channel=True, op_types_to_quantize=["MatMul", "Gemm"])
        manifest = {"model": MODELS[kind], "source_hashes": hashes,
                    "revision": "local content-addressed snapshot; see source_hashes",
                    "fp32": {"file": path.name, "sha256": sha256(path)},
                    "int8": {"file": quantized.name, "sha256": sha256(quantized)}}
        (output / "manifest.json").write_text(json.dumps(manifest, indent=2))
        print(f"Exported {kind}: {path.stat().st_size} bytes; int8 {quantized.stat().st_size}", flush=True)


if __name__ == "__main__":
    main()
