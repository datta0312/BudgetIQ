"""Document registry management for BudgetIQ Phase 3.

Maintains metadata and extraction status for all Union Budget documents in a
JSON-based registry.
"""

import json
import os
from pathlib import Path
from typing import Dict, Any, List, Optional
from datetime import datetime, timezone

# Base directories relative to backend root
BACKEND_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.getenv("BUDGETIQ_DATA_DIR", str(BACKEND_DIR / "data")))
DOCUMENTS_DIR = DATA_DIR / "documents"
EXTRACTED_DIR = DATA_DIR / "extracted"
REGISTRY_FILE = DATA_DIR / "document_registry.json"


def get_documents_dir() -> Path:
    """Return the absolute path to the local documents folder."""
    DOCUMENTS_DIR.mkdir(parents=True, exist_ok=True)
    return DOCUMENTS_DIR


def get_extracted_dir() -> Path:
    """Return the absolute path to the extracted text folder."""
    EXTRACTED_DIR.mkdir(parents=True, exist_ok=True)
    return EXTRACTED_DIR


def load_registry() -> List[Dict[str, Any]]:
    """Load all registered documents from the JSON registry file."""
    if not REGISTRY_FILE.exists():
        return []

    try:
        with open(REGISTRY_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
            return data if isinstance(data, list) else []
    except Exception:
        return []


def save_registry(documents: List[Dict[str, Any]]) -> None:
    """Save the document list to the JSON registry file."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    with open(REGISTRY_FILE, "w", encoding="utf-8") as f:
        json.dump(documents, f, indent=2, ensure_ascii=False)


def list_documents() -> List[Dict[str, Any]]:
    """Return all registered documents, syncing any new PDFs in the documents folder."""
    sync_documents_folder()
    return load_registry()


def get_document_by_id(document_id: str) -> Optional[Dict[str, Any]]:
    """Retrieve metadata for a specific document by its ID."""
    documents = load_registry()
    for doc in documents:
        if doc.get("document_id") == document_id:
            return doc
    return None


def register_document(
    document_id: str,
    title: str,
    financial_year: str,
    filename: str,
    source_url: Optional[str] = None,
    total_pages: int = 0,
    pages_with_text: int = 0,
    status: str = "pending",
    extracted_file: Optional[str] = None,
    error_message: Optional[str] = None,
) -> Dict[str, Any]:
    """Register a new document or update an existing document's metadata."""
    documents = load_registry()
    now_iso = datetime.now(timezone.utc).isoformat()
    file_path = str(DOCUMENTS_DIR / filename)

    existing_index = next(
        (i for i, d in enumerate(documents) if d.get("document_id") == document_id),
        None,
    )

    doc_record: Dict[str, Any] = {
        "document_id": document_id,
        "title": title,
        "financial_year": financial_year,
        "filename": filename,
        "file_path": file_path,
        "source_url": source_url,
        "total_pages": total_pages,
        "pages_with_text": pages_with_text,
        "status": status,
        "extracted_file": extracted_file,
        "error_message": error_message,
        "updated_at": now_iso,
    }

    if existing_index is not None:
        # Preserve original source_url if not provided in update
        if not source_url:
            doc_record["source_url"] = documents[existing_index].get("source_url")
        documents[existing_index] = doc_record
    else:
        documents.append(doc_record)

    save_registry(documents)
    return doc_record


def update_document_extraction(
    document_id: str,
    total_pages: int,
    pages_with_text: int,
    extracted_file: str,
    status: str = "completed",
    error_message: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """Update extraction status and page counts for a document."""
    documents = load_registry()
    for doc in documents:
        if doc.get("document_id") == document_id:
            doc["total_pages"] = total_pages
            doc["pages_with_text"] = pages_with_text
            doc["extracted_file"] = extracted_file
            doc["status"] = status
            doc["error_message"] = error_message
            doc["updated_at"] = datetime.now(timezone.utc).isoformat()
            save_registry(documents)
            return doc
    return None


def sync_documents_folder() -> None:
    """Detect any PDF files in data/documents and register them if not present."""
    docs_dir = get_documents_dir()
    registry = load_registry()
    registered_files = {doc.get("filename") for doc in registry}

    changed = False
    for pdf_path in docs_dir.glob("*.pdf"):
        if pdf_path.name not in registered_files:
            # Generate a clean ID and title from filename
            doc_id = pdf_path.stem.lower().replace("_", "-").replace(" ", "-")
            title = pdf_path.stem.replace("_", " ").title()
            now_iso = datetime.now(timezone.utc).isoformat()

            # Infer financial year if present in filename, default to 2026-27
            year = "2026-27"
            if "2025" in pdf_path.name:
                year = "2025-26"
            elif "2024" in pdf_path.name:
                year = "2024-25"

            registry.append(
                {
                    "document_id": doc_id,
                    "title": title,
                    "financial_year": year,
                    "filename": pdf_path.name,
                    "file_path": str(pdf_path),
                    "source_url": None,
                    "total_pages": 0,
                    "pages_with_text": 0,
                    "status": "pending",
                    "extracted_file": None,
                    "error_message": None,
                    "updated_at": now_iso,
                }
            )
            registered_files.add(pdf_path.name)
            changed = True

    if changed:
        save_registry(registry)
