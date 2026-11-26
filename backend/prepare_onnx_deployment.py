"""Package validated serving assets locally, or unpack them during Render build.

--pack creates two ZIPs below deployment_models (no API keys or Torch weights).
Default safely unpacks those archives and verifies validation/artifact hashes.
"""
import argparse
import json
from pathlib import Path
import zipfile
from local_onnx import ROOT, MODELS, model_dir, sha256


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pack", action="store_true")
    args = parser.parse_args()
    report = json.loads((ROOT / "onnx_compatibility.json").read_text())
    if not report["accepted"]["fp32"]:
        raise RuntimeError("FP32 compatibility has not passed")
    bundle = ROOT / "deployment_models"
    bundle.mkdir(exist_ok=True)
    for kind in MODELS:
        source = model_dir(kind)
        archive = bundle / f"{kind}.zip"
        if args.pack:
            manifest_path = source / "onnx" / "manifest.json"
            manifest = json.loads(manifest_path.read_text())
            if sha256(manifest_path) != report["manifests"][kind]:
                raise RuntimeError("Validation does not match this model export")
            files = [name for name in manifest["source_hashes"] if not name.endswith(".safetensors")]
            files += ["onnx/manifest.json", "onnx/" + manifest["fp32"]["file"]]
            with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as output:
                for name in files:
                    output.write(source / name, name)
        else:
            with zipfile.ZipFile(archive) as data:
                for entry in data.infolist():
                    target = (source / entry.filename).resolve()
                    if not target.is_relative_to(source.resolve()):
                        raise RuntimeError("Unsafe archive path")
                    # Never overwrite existing model files with different bytes.
                    if target.exists():
                        with data.open(entry) as stream:
                            import hashlib
                            digest = hashlib.file_digest(stream, "sha256").hexdigest()
                        if sha256(target) != digest:
                            raise RuntimeError(f"Existing file differs: {target}")
                    else:
                        data.extract(entry, source)
        manifest_path = source / "onnx" / "manifest.json"
        manifest = json.loads(manifest_path.read_text())
        assert sha256(manifest_path) == report["manifests"][kind]
        assert sha256(source / "onnx" / manifest["fp32"]["file"]) == manifest["fp32"]["sha256"]
        print(f"Verified {kind}; bundle {archive.stat().st_size} bytes")


if __name__ == "__main__":
    main()
