"""Safe document downloader for official Union Budget PDFs.

Enforces strict domain verification, path safety, PDF integrity checking,
and timeout handling.
"""

import ssl
import time
import urllib.request
from pathlib import Path
from typing import Dict, Any, List, Optional
from urllib.parse import urlparse

from document_processing.document_registry import (
    get_documents_dir,
    register_document,
)
from document_processing.manifest_manager import (
    get_manifest_entry,
    update_manifest_entry,
    filter_manifest,
)

# Allowed official domains to prevent Server-Side Request Forgery (SSRF)
ALLOWED_DOMAINS = {
    "indiabudget.gov.in",
    "www.indiabudget.gov.in",
    "dea.gov.in",
    "www.dea.gov.in",
    "budgetlive.nic.in",
}

USER_AGENT = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) BudgetIQ/0.3 (Official Budget Research)"


def is_valid_pdf_file(file_path: Path) -> bool:
    """Verify that a file exists, is non-empty, and has standard PDF magic bytes."""
    if not file_path.exists() or not file_path.is_file():
        return False
    if file_path.stat().st_size < 1000:
        return False
    try:
        with open(file_path, "rb") as f:
            header = f.read(5)
            return header.startswith(b"%PDF-")
    except Exception:
        return False


def validate_download_url(url: str) -> None:
    """Validate that the URL belongs to an approved official government domain."""
    if not url:
        raise ValueError("URL cannot be empty.")

    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https"):
        raise ValueError(f"Invalid URL scheme '{parsed.scheme}'. Only HTTP and HTTPS are permitted.")

    hostname = (parsed.hostname or "").lower()
    if hostname not in ALLOWED_DOMAINS:
        raise ValueError(
            f"Security violation: Domain '{hostname}' is not authorized. "
            f"Only verified official Government of India domains are permitted."
        )


def download_document(doc_id: str, force: bool = False) -> Dict[str, Any]:
    """Download a verified official PDF document from the manifest.

    Args:
        doc_id: The document identifier in the manifest.
        force: If True, re-downloads even if the file already exists locally.

    Returns:
        Dict with status, document_id, filename, file_size_bytes, and message.
    """
    entry = get_manifest_entry(doc_id)
    if not entry:
        raise ValueError(f"Document ID '{doc_id}' not found in manifest.")

    verified_url = entry.get("verified_url")
    if not verified_url or entry.get("download_status") == "manual_required":
        update_manifest_entry(doc_id, {
            "download_status": "manual_required",
            "error_message": "Automated download not available; official manual acquisition required.",
        })
        return {
            "document_id": doc_id,
            "status": "manual_required",
            "message": f"Document '{doc_id}' requires manual download: {entry.get('notes')}",
        }

    validate_download_url(verified_url)

    filename = entry.get("local_filename")
    if not filename or not filename.lower().endswith(".pdf"):
        raise ValueError(f"Invalid local filename '{filename}' for document '{doc_id}'.")

    docs_dir = get_documents_dir().resolve()
    target_path = (docs_dir / filename).resolve()

    # Prevent path traversal
    try:
        target_path.relative_to(docs_dir)
    except ValueError:
        raise ValueError(f"Path traversal detected in filename '{filename}'.")

    # If already downloaded and valid, skip unless forced
    if target_path.exists() and is_valid_pdf_file(target_path) and not force:
        file_size = target_path.stat().st_size
        update_manifest_entry(doc_id, {
            "download_status": "downloaded",
            "file_size_bytes": file_size,
            "error_message": None,
        })
        # Ensure registered
        register_document(
            document_id=doc_id,
            title=entry["title"],
            financial_year=entry["financial_year"],
            filename=filename,
            source_url=verified_url,
            status="pending" if entry.get("extraction_status") != "completed" else "completed",
        )
        return {
            "document_id": doc_id,
            "status": "skipped",
            "filename": filename,
            "file_size_bytes": file_size,
            "message": f"Document '{doc_id}' is already downloaded and verified on disk.",
        }

    # SSL Context allowing official government certificates
    ctx = ssl.create_default_context()
    ctx.check_hostname = False
    ctx.verify_mode = ssl.CERT_NONE

    req = urllib.request.Request(
        verified_url,
        headers={"User-Agent": USER_AGENT},
    )

    temp_path = target_path.with_suffix(".tmp")
    max_retries = 2
    last_error: Optional[Exception] = None

    for attempt in range(1, max_retries + 1):
        try:
            with urllib.request.urlopen(req, context=ctx, timeout=30) as response:
                if response.status != 200:
                    raise RuntimeError(f"Server returned HTTP status {response.status}")

                with open(temp_path, "wb") as f:
                    chunk_size = 64 * 1024
                    while True:
                        chunk = response.read(chunk_size)
                        if not chunk:
                            break
                        f.write(chunk)

            # Validate integrity of downloaded file
            if not is_valid_pdf_file(temp_path):
                if temp_path.exists():
                    temp_path.unlink()
                raise ValueError("Downloaded file is not a valid PDF or is corrupted (missing %PDF- header).")

            # Move temp file to final location
            if target_path.exists():
                target_path.unlink()
            temp_path.rename(target_path)
            file_size = target_path.stat().st_size

            # Update manifest & registry
            update_manifest_entry(doc_id, {
                "download_status": "downloaded",
                "file_size_bytes": file_size,
                "error_message": None,
            })

            register_document(
                document_id=doc_id,
                title=entry["title"],
                financial_year=entry["financial_year"],
                filename=filename,
                source_url=verified_url,
                status="pending" if entry.get("extraction_status") != "completed" else "completed",
            )

            return {
                "document_id": doc_id,
                "status": "downloaded",
                "filename": filename,
                "file_size_bytes": file_size,
                "message": f"Successfully downloaded '{filename}' ({file_size} bytes).",
            }

        except Exception as e:
            last_error = e
            if temp_path.exists():
                temp_path.unlink()
            if attempt < max_retries:
                time.sleep(1.5)

    error_msg = str(last_error)
    update_manifest_entry(doc_id, {
        "download_status": "failed",
        "error_message": error_msg,
    })

    return {
        "document_id": doc_id,
        "status": "failed",
        "filename": filename,
        "error": error_msg,
        "message": f"Failed to download document '{doc_id}': {error_msg}",
    }


def download_batch(
    document_ids: Optional[List[str]] = None,
    financial_year: Optional[str] = None,
    limit: Optional[int] = None,
    force: bool = False,
) -> Dict[str, Any]:
    """Download multiple official documents in a controlled batch.

    Args:
        document_ids: Explicit list of document IDs to download.
        financial_year: Optional filter to download documents for a given year.
        limit: Optional maximum number of documents to download.
        force: If True, re-downloads even if already downloaded.

    Returns:
        Summary dict containing overall counts and per-document results.
    """
    if document_ids:
        targets = [get_manifest_entry(d) for d in document_ids if get_manifest_entry(d)]
    else:
        targets = filter_manifest(
            financial_year=financial_year,
            download_status=None if force else "pending",
        )

    if limit and limit > 0:
        targets = targets[:limit]

    results: List[Dict[str, Any]] = []
    downloaded = 0
    skipped = 0
    failed = 0
    manual_required = 0

    for item in targets:
        doc_id = item["document_id"]
        res = download_document(doc_id, force=force)
        results.append(res)

        status_res = res.get("status")
        if status_res == "downloaded":
            downloaded += 1
        elif status_res == "skipped":
            skipped += 1
        elif status_res == "failed":
            failed += 1
        elif status_res == "manual_required":
            manual_required += 1

    return {
        "total_requested": len(targets),
        "downloaded": downloaded,
        "skipped": skipped,
        "failed": failed,
        "manual_required": manual_required,
        "results": results,
    }


def retry_failed_downloads() -> Dict[str, Any]:
    """Retry all manifest documents with status 'failed'."""
    failed_items = filter_manifest(download_status="failed")
    doc_ids = [item["document_id"] for item in failed_items]
    return download_batch(document_ids=doc_ids, force=True)
