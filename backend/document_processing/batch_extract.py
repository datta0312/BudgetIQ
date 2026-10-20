"""Batch PDF text extraction service for BudgetIQ.

Orchestrates page-by-page text extraction for multiple budget documents,
updates manifest and registry tracking, and handles errors gracefully.
"""

from pathlib import Path
from typing import Dict, Any, List, Optional

from document_processing.document_registry import (
    get_documents_dir,
    get_extracted_dir,
    update_document_extraction,
    register_document,
)
from document_processing.extract_text import extract_text_from_pdf
from document_processing.manifest_manager import (
    get_manifest_entry,
    update_manifest_entry,
    filter_manifest,
)


def extract_single(doc_id: str, force: bool = False) -> Dict[str, Any]:
    """Extract text from a downloaded document by document ID.

    Args:
        doc_id: Manifest document identifier.
        force: If True, re-extracts even if already completed.

    Returns:
        Dict with extraction results and metadata.
    """
    entry = get_manifest_entry(doc_id)
    if not entry:
        raise ValueError(f"Document ID '{doc_id}' not found in manifest.")

    filename = entry.get("local_filename")
    docs_dir = get_documents_dir().resolve()
    pdf_path = (docs_dir / filename).resolve()

    if not pdf_path.exists():
        update_manifest_entry(doc_id, {
            "extraction_status": "failed",
            "error_message": f"Local PDF '{filename}' does not exist. Please download it first.",
        })
        return {
            "document_id": doc_id,
            "status": "failed",
            "error": f"File '{filename}' not found. Download before extracting.",
        }

    # Skip if already completed and not force
    if entry.get("extraction_status") == "completed" and not force:
        extracted_file = get_extracted_dir() / f"{doc_id}.json"
        if extracted_file.exists():
            return {
                "document_id": doc_id,
                "status": "skipped",
                "filename": filename,
                "total_pages": entry.get("total_pages", 0),
                "pages_with_text": entry.get("pages_with_text", 0),
                "extracted_file": str(extracted_file),
                "message": f"Document '{doc_id}' already extracted; skipped.",
            }

    extracted_dir = get_extracted_dir()

    try:
        result = extract_text_from_pdf(
            file_path=pdf_path,
            document_id=doc_id,
            financial_year=entry.get("financial_year", "Unknown"),
            title=entry.get("title"),
            output_dir=extracted_dir,
        )

        total_pages = result["total_pages"]
        pages_with_text = result["pages_with_text"]
        out_file = result.get("output_file")

        # Update manifest
        update_manifest_entry(doc_id, {
            "extraction_status": "completed",
            "total_pages": total_pages,
            "pages_with_text": pages_with_text,
            "extracted_file": out_file,
            "error_message": None,
        })

        # Update registry
        register_document(
            document_id=doc_id,
            title=entry.get("title", ""),
            financial_year=entry.get("financial_year", ""),
            filename=filename,
            source_url=entry.get("verified_url"),
            total_pages=total_pages,
            pages_with_text=pages_with_text,
            status="completed",
            extracted_file=out_file,
        )

        return {
            "document_id": doc_id,
            "status": "completed",
            "filename": filename,
            "financial_year": entry.get("financial_year"),
            "total_pages": total_pages,
            "pages_with_text": pages_with_text,
            "extracted_file": out_file,
            "message": f"Successfully extracted {pages_with_text}/{total_pages} pages from '{filename}'.",
        }

    except Exception as e:
        err_msg = str(e)
        update_manifest_entry(doc_id, {
            "extraction_status": "failed",
            "error_message": err_msg,
        })
        register_document(
            document_id=doc_id,
            title=entry.get("title", ""),
            financial_year=entry.get("financial_year", ""),
            filename=filename,
            source_url=entry.get("verified_url"),
            total_pages=0,
            pages_with_text=0,
            status="failed",
            error_message=err_msg,
        )
        return {
            "document_id": doc_id,
            "status": "failed",
            "filename": filename,
            "error": err_msg,
            "message": f"Extraction failed for '{doc_id}': {err_msg}",
        }


def extract_batch(
    document_ids: Optional[List[str]] = None,
    financial_year: Optional[str] = None,
    limit: Optional[int] = None,
    force: bool = False,
) -> Dict[str, Any]:
    """Run text extraction across multiple downloaded documents.

    Args:
        document_ids: Explicit list of document IDs to process.
        financial_year: Optional year filter.
        limit: Optional maximum number of documents to extract.
        force: If True, re-extracts already completed files.

    Returns:
        Summary dict containing counts and individual document results.
    """
    if document_ids:
        targets = [get_manifest_entry(d) for d in document_ids if get_manifest_entry(d)]
    else:
        # Get downloaded documents
        targets = filter_manifest(
            financial_year=financial_year,
            download_status="downloaded",
            extraction_status=None if force else "pending",
        )

    if limit and limit > 0:
        targets = targets[:limit]

    results: List[Dict[str, Any]] = []
    completed = 0
    skipped = 0
    failed = 0
    total_pages_all = 0
    pages_with_text_all = 0

    for item in targets:
        doc_id = item["document_id"]
        res = extract_single(doc_id, force=force)
        results.append(res)

        st = res.get("status")
        if st == "completed":
            completed += 1
            total_pages_all += res.get("total_pages", 0)
            pages_with_text_all += res.get("pages_with_text", 0)
        elif st == "skipped":
            skipped += 1
            total_pages_all += res.get("total_pages", 0)
            pages_with_text_all += res.get("pages_with_text", 0)
        elif st == "failed":
            failed += 1

    return {
        "total_requested": len(targets),
        "completed": completed,
        "skipped": skipped,
        "failed": failed,
        "total_pages_processed": total_pages_all,
        "total_pages_with_text": pages_with_text_all,
        "results": results,
    }


def retry_failed_extractions() -> Dict[str, Any]:
    """Retry extraction for all documents with status 'failed'."""
    failed_items = filter_manifest(extraction_status="failed")
    doc_ids = [d["document_id"] for d in failed_items]
    return extract_batch(document_ids=doc_ids, force=True)
