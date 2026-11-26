"""Text chunking service for BudgetIQ Phase 4.

Splits extracted Union Budget documents into overlapping semantic chunks of
approximately 800 characters with 150 characters of overlap, preserving full
lineage metadata (document ID, financial year, document type, page numbers).
"""

import json
import os
import hashlib
from pathlib import Path
from typing import Dict, Any, List, Optional
from datetime import datetime, timezone

from document_processing.document_registry import get_extracted_dir
from document_processing.manifest_manager import (
    load_manifest,
    get_manifest_entry,
    update_manifest_entry,
    filter_manifest,
)

BACKEND_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.getenv("BUDGETIQ_DATA_DIR", str(BACKEND_DIR / "data")))
CHUNKS_DIR = DATA_DIR / "chunks"

DEFAULT_CHUNK_SIZE = 800
DEFAULT_CHUNK_OVERLAP = 150


def get_chunks_dir() -> Path:
    """Return the absolute path to the chunks folder, creating it if needed."""
    CHUNKS_DIR.mkdir(parents=True, exist_ok=True)
    return CHUNKS_DIR


def split_text_into_chunks(
    text: str,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> List[str]:
    """Split clean text into chunks of approx chunk_size characters with overlap.

    Respects natural paragraph, sentence, and word boundaries when possible.
    Safely handles short texts, single sentences, and irregular formatting.

    Args:
        text: Raw page or section text.
        chunk_size: Desired chunk size in characters (~800).
        overlap: Character overlap between consecutive chunks (~150).

    Returns:
        List of non-empty text chunks.
    """
    clean_text = text.strip()
    if not clean_text:
        return []

    if len(clean_text) <= chunk_size:
        return [clean_text]

    chunks: List[str] = []
    text_len = len(clean_text)
    start = 0

    while start < text_len:
        target_end = start + chunk_size

        if target_end >= text_len:
            final_chunk = clean_text[start:].strip()
            if final_chunk:
                chunks.append(final_chunk)
            break

        # Search for a natural boundary near target_end
        # Window: [target_end - 120, target_end + 60]
        search_start = max(start + 400, target_end - 120)
        search_end = min(text_len, target_end + 60)
        substring = clean_text[search_start:search_end]

        best_boundary = -1
        # Priority order of split delimiters: paragraph > sentence > line > clause > word
        delimiters = ["\n\n", ".\n", ". ", "? ", "! ", "\n", "; ", ", ", " "]
        for delim in delimiters:
            pos = substring.rfind(delim)
            if pos != -1:
                delim_offset = len(delim) if delim in [". ", "? ", "! ", "; ", ", "] else len(delim)
                cand = search_start + pos + delim_offset
                if cand > start:
                    best_boundary = cand
                    break

        if best_boundary != -1:
            target_end = best_boundary

        chunk_candidate = clean_text[start:target_end].strip()
        if chunk_candidate:
            chunks.append(chunk_candidate)

        # Calculate next window start with overlap
        next_start = target_end - overlap
        if next_start > start and next_start < target_end:
            # Advance to the next word boundary near next_start to avoid chopping a word
            space_pos = clean_text.find(" ", next_start, min(text_len, next_start + 40))
            if space_pos != -1:
                next_start = space_pos + 1

        if next_start <= start:
            next_start = start + max(1, chunk_size - overlap)

        start = next_start

    return chunks


def chunk_extracted_document(
    doc_id: str,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_CHUNK_OVERLAP,
    force: bool = False,
) -> Dict[str, Any]:
    """Chunk a single extracted document by its document ID.

    Reads the verified extracted JSON file, slices readable pages into chunks,
    attaches metadata to every chunk, and saves the output to data/chunks/{doc_id}.json.

    Args:
        doc_id: Manifest document identifier.
        chunk_size: Target character length per chunk.
        overlap: Character overlap between chunks.
        force: If True, re-chunks even if output already exists.

    Returns:
        Dict detailing the chunking results and metadata.
    """
    chunks_dir = get_chunks_dir()
    output_file = chunks_dir / f"{doc_id}.json"

    # 1. Skip if already chunked and not forced
    entry = get_manifest_entry(doc_id)
    if not force and output_file.exists():
        try:
            with open(output_file, "r", encoding="utf-8") as f:
                existing_data = json.load(f)
                chunk_list = existing_data.get("chunks", [])
                if len(chunk_list) > 0:
                    return {
                        "document_id": doc_id,
                        "status": "skipped",
                        "title": existing_data.get("title", ""),
                        "financial_year": existing_data.get("financial_year", ""),
                        "doc_type": existing_data.get("doc_type", ""),
                        "total_chunks": len(chunk_list),
                        "chunked_file": str(output_file),
                        "message": f"Document '{doc_id}' already chunked ({len(chunk_list)} chunks); skipped.",
                    }
        except Exception:
            pass  # If file is malformed, re-process

    # 2. Check for extracted JSON file
    extracted_dir = get_extracted_dir()
    extracted_file = extracted_dir / f"{doc_id}.json"

    if not extracted_file.exists():
        err = f"Extracted JSON file not found at '{extracted_file}'. Run text extraction first."
        update_manifest_entry(doc_id, {
            "chunking_status": "failed",
            "error_message": err,
        })
        return {
            "document_id": doc_id,
            "status": "failed",
            "error": err,
            "message": f"Chunking failed for '{doc_id}': extracted file does not exist.",
        }

    # 3. Read and validate extracted JSON safely
    try:
        with open(extracted_file, "r", encoding="utf-8") as f:
            doc_data = json.load(f)
    except json.JSONDecodeError as jde:
        err = f"Malformed JSON in extracted file '{extracted_file.name}': {str(jde)}"
        update_manifest_entry(doc_id, {
            "chunking_status": "failed",
            "error_message": err,
        })
        return {
            "document_id": doc_id,
            "status": "failed",
            "error": err,
            "message": f"Chunking failed for '{doc_id}': JSON is malformed.",
        }
    except Exception as e:
        err = f"Failed to read '{extracted_file.name}': {str(e)}"
        update_manifest_entry(doc_id, {
            "chunking_status": "failed",
            "error_message": err,
        })
        return {
            "document_id": doc_id,
            "status": "failed",
            "error": err,
            "message": f"Chunking failed for '{doc_id}': {str(e)}",
        }

    # 4. Resolve metadata
    manifest_entry = entry or {}
    financial_year = manifest_entry.get("financial_year") or doc_data.get("financial_year", "Unknown")
    doc_type = manifest_entry.get("doc_type") or "budget_document"
    title = manifest_entry.get("title") or doc_data.get("title", doc_id)
    filename = manifest_entry.get("local_filename") or doc_data.get("filename", "")

    pages = doc_data.get("pages", [])
    if not isinstance(pages, list) or len(pages) == 0:
        err = f"Extracted document '{doc_id}' contains no pages list."
        update_manifest_entry(doc_id, {
            "chunking_status": "failed",
            "error_message": err,
        })
        return {
            "document_id": doc_id,
            "status": "failed",
            "error": err,
            "message": f"Chunking failed for '{doc_id}': no pages found in extracted data.",
        }

    # 5. Process pages into chunks
    chunks: List[Dict[str, Any]] = []
    seen_hashes = set()
    duplicate_chunks_count = 0
    empty_pages_count = 0
    total_characters = 0

    chunk_counter = 0

    for page_obj in pages:
        if not isinstance(page_obj, dict):
            continue

        page_num = page_obj.get("page_number", 0)
        has_text = page_obj.get("has_text", False)
        raw_text = page_obj.get("text", "")

        # Safe handling of empty pages or pages without text
        if not has_text or not raw_text or not raw_text.strip():
            empty_pages_count += 1
            continue

        page_chunks = split_text_into_chunks(raw_text, chunk_size=chunk_size, overlap=overlap)

        for page_chunk_idx, chunk_str in enumerate(page_chunks):
            # Duplicate detection via SHA256 of normalized text
            chunk_hash = hashlib.sha256(chunk_str.strip().encode("utf-8")).hexdigest()
            if chunk_hash in seen_hashes:
                duplicate_chunks_count += 1
                continue
            seen_hashes.add(chunk_hash)

            chunk_counter += 1
            chunk_id = f"{doc_id}-c{chunk_counter:04d}"
            char_count = len(chunk_str)
            total_characters += char_count

            chunk_record: Dict[str, Any] = {
                "chunk_id": chunk_id,
                "document_id": doc_id,
                "chunk_index": chunk_counter - 1,
                "page_number": page_num,
                "page_range": [page_num, page_num],
                "financial_year": financial_year,
                "doc_type": doc_type,
                "title": title,
                "character_count": char_count,
                "text": chunk_str,
            }
            chunks.append(chunk_record)

    # 6. Verify that chunks exist (Requirement 8)
    if len(chunks) == 0:
        err = f"No text chunks were generated for '{doc_id}' (all pages were empty or missing text)."
        update_manifest_entry(doc_id, {
            "chunking_status": "failed",
            "error_message": err,
        })
        return {
            "document_id": doc_id,
            "status": "failed",
            "error": err,
            "message": f"Chunking failed for '{doc_id}': 0 readable chunks created.",
        }

    # 7. Save output JSON under backend/data/chunks/{doc_id}.json
    created_at = datetime.now(timezone.utc).isoformat()
    output_payload: Dict[str, Any] = {
        "document_id": doc_id,
        "title": title,
        "financial_year": financial_year,
        "doc_type": doc_type,
        "filename": filename,
        "total_chunks": len(chunks),
        "chunk_size": chunk_size,
        "chunk_overlap": overlap,
        "total_characters": total_characters,
        "empty_pages_skipped": empty_pages_count,
        "duplicates_skipped": duplicate_chunks_count,
        "created_at": created_at,
        "chunks": chunks,
    }

    try:
        with open(output_file, "w", encoding="utf-8") as f:
            json.dump(output_payload, f, indent=2, ensure_ascii=False)
    except Exception as e:
        err = f"Failed to write chunk file '{output_file.name}': {str(e)}"
        update_manifest_entry(doc_id, {
            "chunking_status": "failed",
            "error_message": err,
        })
        return {
            "document_id": doc_id,
            "status": "failed",
            "error": err,
            "message": f"Chunking write error for '{doc_id}': {str(e)}",
        }

    # 8. Mark as completed ONLY after verifying file exists and has chunks (Requirement 8)
    if not output_file.exists() or output_file.stat().st_size == 0:
        err = f"Chunk file '{output_file}' could not be verified on disk."
        update_manifest_entry(doc_id, {
            "chunking_status": "failed",
            "error_message": err,
        })
        return {
            "document_id": doc_id,
            "status": "failed",
            "error": err,
            "message": f"Chunking verification failed for '{doc_id}'.",
        }

    update_manifest_entry(doc_id, {
        "chunking_status": "completed",
        "total_chunks": len(chunks),
        "chunked_file": str(output_file),
        "error_message": None,
    })

    return {
        "document_id": doc_id,
        "status": "completed",
        "filename": filename,
        "financial_year": financial_year,
        "doc_type": doc_type,
        "total_chunks": len(chunks),
        "chunked_file": str(output_file),
        "empty_pages_skipped": empty_pages_count,
        "duplicates_skipped": duplicate_chunks_count,
        "message": f"Successfully created {len(chunks)} chunks for '{doc_id}' saved to {output_file.name}.",
    }


def chunk_batch(
    document_ids: Optional[List[str]] = None,
    financial_year: Optional[str] = None,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_CHUNK_OVERLAP,
    limit: Optional[int] = None,
    force: bool = False,
) -> Dict[str, Any]:
    """Run text chunking across verified extracted documents.

    Only reads successfully extracted JSON files that actually exist (Requirement 1).

    Args:
        document_ids: Explicit list of document IDs to chunk.
        financial_year: Filter by financial year.
        chunk_size: Desired chunk size (~800 characters).
        overlap: Desired chunk overlap (~150 characters).
        limit: Maximum number of documents to chunk in this execution.
        force: If True, re-chunks documents that were already completed.

    Returns:
        Summary dict containing counts and individual document results.
    """
    extracted_dir = get_extracted_dir()

    # Identify candidate documents
    if document_ids:
        candidate_entries = [get_manifest_entry(d) for d in document_ids if get_manifest_entry(d)]
    else:
        # Filter manifest entries that have extraction_status == "completed"
        candidate_entries = filter_manifest(
            financial_year=financial_year,
            extraction_status="completed",
        )

    # Filter to only documents whose extracted JSON file actually exists on disk (Requirement 1)
    valid_targets = []
    for item in candidate_entries:
        doc_id = item["document_id"]
        extracted_path = extracted_dir / f"{doc_id}.json"
        if extracted_path.exists() and extracted_path.is_file() and extracted_path.stat().st_size > 0:
            valid_targets.append(item)

    if limit and limit > 0:
        valid_targets = valid_targets[:limit]

    results: List[Dict[str, Any]] = []
    completed = 0
    skipped = 0
    failed = 0
    total_chunks_created = 0

    for item in valid_targets:
        doc_id = item["document_id"]
        res = chunk_extracted_document(
            doc_id=doc_id,
            chunk_size=chunk_size,
            overlap=overlap,
            force=force,
        )
        results.append(res)

        status = res.get("status")
        if status == "completed":
            completed += 1
            total_chunks_created += res.get("total_chunks", 0)
        elif status == "skipped":
            skipped += 1
            total_chunks_created += res.get("total_chunks", 0)
        elif status == "failed":
            failed += 1

    return {
        "total_requested": len(valid_targets),
        "completed": completed,
        "skipped": skipped,
        "failed": failed,
        "total_chunks_created": total_chunks_created,
        "chunk_size": chunk_size,
        "chunk_overlap": overlap,
        "results": results,
    }


def get_chunking_summary() -> Dict[str, Any]:
    """Calculate summary statistics for chunked documents and chunks.

    Returns:
        Dict with total counts, averages, and breakdowns by year and doc_type.
    """
    manifest = load_manifest()
    chunks_dir = get_chunks_dir()

    total_manifest = len(manifest)
    total_extracted = sum(1 for m in manifest if m.get("extraction_status") == "completed")
    
    # Read all actual chunk JSON files on disk
    chunk_files = list(chunks_dir.glob("*.json"))
    
    total_chunks_count = 0
    total_chars_count = 0
    doc_chunk_stats: List[Dict[str, Any]] = []
    by_year: Dict[str, Dict[str, int]] = {}
    by_type: Dict[str, Dict[str, int]] = {}

    for cf in sorted(chunk_files):
        doc_id = cf.stem
        try:
            with open(cf, "r", encoding="utf-8") as f:
                cdata = json.load(f)
            
            n_chunks = cdata.get("total_chunks", len(cdata.get("chunks", [])))
            n_chars = cdata.get("total_characters", sum(c.get("character_count", len(c.get("text", ""))) for c in cdata.get("chunks", [])))
            fy = cdata.get("financial_year", "Unknown")
            dtype = cdata.get("doc_type", "Unknown")
            title = cdata.get("title", doc_id)

            total_chunks_count += n_chunks
            total_chars_count += n_chars

            doc_chunk_stats.append({
                "document_id": doc_id,
                "title": title,
                "financial_year": fy,
                "doc_type": dtype,
                "total_chunks": n_chunks,
                "total_characters": n_chars,
                "chunk_file": str(cf),
            })

            # Year breakdown
            if fy not in by_year:
                by_year[fy] = {"documents": 0, "chunks": 0}
            by_year[fy]["documents"] += 1
            by_year[fy]["chunks"] += n_chunks

            # Type breakdown
            if dtype not in by_type:
                by_type[dtype] = {"documents": 0, "chunks": 0}
            by_type[dtype]["documents"] += 1
            by_type[dtype]["chunks"] += n_chunks

        except Exception:
            continue

    chunked_docs_count = len(doc_chunk_stats)
    avg_chunks = round(total_chunks_count / chunked_docs_count, 1) if chunked_docs_count > 0 else 0.0
    avg_size = round(total_chars_count / total_chunks_count, 1) if total_chunks_count > 0 else 0.0

    return {
        "total_documents_manifest": total_manifest,
        "total_extracted_documents": total_extracted,
        "total_chunked_documents": chunked_docs_count,
        "total_chunks_created": total_chunks_count,
        "average_chunks_per_document": avg_chunks,
        "average_chunk_size_chars": avg_size,
        "by_financial_year": by_year,
        "by_doc_type": by_type,
        "documents": doc_chunk_stats,
    }
