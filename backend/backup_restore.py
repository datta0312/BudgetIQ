"""Backup and Restoration Utility for BudgetIQ Persistent Data.

Provides a safe, reliable procedure for backing up and restoring:
- Persistent ChromaDB vector database (backend/data/chroma_db/)
- Document chunks (backend/data/chunks/)
- Extracted JSON documents (backend/data/extracted/)
- Original official budget PDFs (backend/data/documents/)
- Manifest and registry files (document_manifest.json, document_registry.json)

Usage:
    python backup_restore.py backup [--output <path>]
    python backup_restore.py restore [--input <path>] [--force]
    python backup_restore.py verify
"""

import os
import sys
import json
import tarfile
import hashlib
import argparse
from pathlib import Path
from datetime import datetime, timezone

BACKEND_DIR = Path(__file__).resolve().parent
DATA_DIR = BACKEND_DIR / "data"
DEFAULT_BACKUP_DIR = BACKEND_DIR / "backups"


def get_sha256(filepath: Path) -> str:
    """Compute SHA-256 hash of a file."""
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def create_backup(output_path: Path = None) -> Path:
    """Create a compressed tar.gz archive of all critical persistent data."""
    if not DATA_DIR.exists():
        raise FileNotFoundError(f"Data directory '{DATA_DIR}' does not exist.")

    DEFAULT_BACKUP_DIR.mkdir(parents=True, exist_ok=True)
    if output_path is None:
        ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%SZ")
        output_path = DEFAULT_BACKUP_DIR / f"budgetiq_data_backup_{ts}.tar.gz"
    else:
        output_path = Path(output_path).resolve()
        output_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"Creating backup archive at: {output_path}")

    # Inspect current state
    chroma_dir = DATA_DIR / "chroma_db"
    chunks_dir = DATA_DIR / "chunks"
    docs_dir = DATA_DIR / "documents"
    extracted_dir = DATA_DIR / "extracted"

    chunk_files = list(chunks_dir.glob("*.json")) if chunks_dir.exists() else []
    pdf_files = list(docs_dir.glob("*.pdf")) if docs_dir.exists() else []

    metadata = {
        "version": "1.0",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "total_chunk_files": len(chunk_files),
        "total_pdf_files": len(pdf_files),
        "data_directory": str(DATA_DIR),
    }

    # Temporary metadata file
    meta_path = DEFAULT_BACKUP_DIR / "backup_manifest.json"
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    with tarfile.open(output_path, "w:gz") as tar:
        # Add metadata manifest
        tar.add(meta_path, arcname="backup_manifest.json")

        # Add data subdirectories and files
        items_to_backup = [
            ("chroma_db", chroma_dir),
            ("chunks", chunks_dir),
            ("extracted", extracted_dir),
            ("documents", docs_dir),
            ("document_manifest.json", DATA_DIR / "document_manifest.json"),
            ("document_registry.json", DATA_DIR / "document_registry.json"),
        ]

        for arcname, src_path in items_to_backup:
            if src_path.exists():
                print(f"  Adding {arcname}...")
                tar.add(src_path, arcname=f"data/{arcname}")
            else:
                print(f"  Warning: {arcname} not found at {src_path}")

    meta_path.unlink(missing_ok=True)

    backup_size = output_path.stat().st_size
    checksum = get_sha256(output_path)
    print(f"\nBackup successfully created!")
    print(f"Archive: {output_path.name} ({backup_size:,} bytes)")
    print(f"SHA-256: {checksum}")
    return output_path


def restore_backup(input_path: Path, force: bool = False) -> bool:
    """Safely restore persistent data from a backup archive."""
    input_path = Path(input_path).resolve()
    if not input_path.exists():
        raise FileNotFoundError(f"Backup archive '{input_path}' not found.")

    print(f"Inspecting backup archive: {input_path}")
    if not tarfile.is_tarfile(input_path):
        raise ValueError(f"File '{input_path}' is not a valid tar archive.")

    with tarfile.open(input_path, "r:gz") as tar:
        members = tar.getmembers()
        # Verify safe paths (prevent traversal)
        for m in members:
            if m.name.startswith("/") or ".." in m.name:
                raise ValueError(f"Security error: Archive contains unsafe member path '{m.name}'.")

        # Extract manifest if present
        meta_member = tar.extractfile("backup_manifest.json") if "backup_manifest.json" in tar.getnames() else None
        if meta_member:
            meta = json.load(meta_member)
            print(f"Backup Metadata:")
            print(f"  Created: {meta.get('created_at')}")
            print(f"  Chunks: {meta.get('total_chunk_files')}")
            print(f"  PDFs: {meta.get('total_pdf_files')}")

        if DATA_DIR.exists() and not force:
            response = input(f"Data directory '{DATA_DIR}' already exists. Overwrite? (y/N): ")
            if response.strip().lower() != "y":
                print("Restore cancelled.")
                return False

        print(f"\nExtracting to {DATA_DIR.parent}...")
        for m in members:
            if m.name != "backup_manifest.json":
                tar.extract(m, path=DATA_DIR.parent)

    print("\nRestore completed successfully!")
    verify_storage()
    return True


def verify_storage() -> bool:
    """Verify integrity of the persistent storage directories and ChromaDB count."""
    print("=== BudgetIQ Storage Integrity Verification ===")
    chroma_dir = DATA_DIR / "chroma_db"
    chunks_dir = DATA_DIR / "chunks"
    docs_dir = DATA_DIR / "documents"

    all_ok = True

    # Check directories
    for name, path in [("ChromaDB", chroma_dir), ("Chunks", chunks_dir), ("Documents", docs_dir)]:
        if path.exists():
            print(f"  [OK] {name} directory exists at {path.name}")
        else:
            print(f"  [FAIL] {name} directory missing at {path}")
            all_ok = False

    # Check chunk files
    chunk_files = list(chunks_dir.glob("*.json")) if chunks_dir.exists() else []
    total_disk_chunks = 0
    for cf in chunk_files:
        try:
            with open(cf, "r", encoding="utf-8") as f:
                d = json.load(f)
                total_disk_chunks += len(d.get("chunks", []))
        except Exception:
            pass
    print(f"  Total chunk JSON files: {len(chunk_files)}")
    print(f"  Total chunks on disk: {total_disk_chunks}")

    # Check ChromaDB
    try:
        import chromadb
        client = chromadb.PersistentClient(path=str(chroma_dir))
        collections = [c.name for c in client.list_collections()]
        if "budgetiq_chunks" in collections:
            col = client.get_collection("budgetiq_chunks")
            db_count = col.count()
            print(f"  [OK] ChromaDB collection 'budgetiq_chunks' found with {db_count} records.")
            if db_count == total_disk_chunks and db_count > 0:
                print(f"  [OK] ChromaDB records match disk chunks perfectly ({db_count}).")
            else:
                print(f"  [WARN] Count mismatch: ChromaDB={db_count}, Disk={total_disk_chunks}")
                all_ok = False
        else:
            print(f"  [FAIL] Collection 'budgetiq_chunks' not found in ChromaDB.")
            all_ok = False
    except Exception as e:
        print(f"  [FAIL] Error connecting to ChromaDB: {e}")
        all_ok = False

    return all_ok


def main():
    parser = argparse.ArgumentParser(description="BudgetIQ Persistent Data Backup & Restore Utility")
    subparsers = parser.add_subparsers(dest="command", required=True)

    backup_parser = subparsers.add_parser("backup", help="Create a backup archive")
    backup_parser.add_argument("--output", "-o", type=str, default=None, help="Output tar.gz file path")

    restore_parser = subparsers.add_parser("restore", help="Restore data from an archive")
    restore_parser.add_argument("--input", "-i", type=str, required=True, help="Input tar.gz file path")
    restore_parser.add_argument("--force", "-f", action="store_true", help="Force overwrite without prompt")

    verify_parser = subparsers.add_parser("verify", help="Verify persistent storage integrity")

    args = parser.parse_args()

    if args.command == "backup":
        create_backup(Path(args.output) if args.output else None)
    elif args.command == "restore":
        restore_backup(Path(args.input), force=args.force)
    elif args.command == "verify":
        verify_storage()


if __name__ == "__main__":
    main()
