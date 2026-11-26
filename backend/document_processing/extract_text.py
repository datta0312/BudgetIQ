"""PDF text extraction service using PyMuPDF (fitz) for BudgetIQ Phase 3."""

import os
import json
from pathlib import Path
from typing import Dict, Any, List, Optional
from datetime import datetime, timezone


def extract_text_from_pdf(
    file_path: str | Path,
    document_id: str,
    financial_year: str,
    title: Optional[str] = None,
    output_dir: Optional[str | Path] = None,
) -> Dict[str, Any]:
    """Extract text from a local PDF file page by page using PyMuPDF.

    Args:
        file_path: Path to the target PDF file.
        document_id: Unique identifier for the document.
        financial_year: Financial year associated with the document (e.g. '2026-27').
        title: Optional human-readable title.
        output_dir: Directory where the extracted JSON file will be saved.

    Returns:
        Dict containing extraction summary and extracted page details.

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If the file is empty, has an invalid extension, or contains 0 pages.
        RuntimeError: If PyMuPDF fails to open or parse the document.
    """
    from isolated_jobs import enabled, run
    if enabled():
        return run("document_processing.extract_text", "extract_text_from_pdf", {
            "file_path": file_path, "document_id": document_id, "financial_year": financial_year,
            "title": title, "output_dir": output_dir})
    import pymupdf  # Load native PDF libraries only for extraction.
    path = Path(file_path).resolve()

    # 1. Validation: file existence
    if not path.exists():
        raise FileNotFoundError(f"PDF file does not exist at path: '{path}'")

    if not path.is_file():
        raise ValueError(f"Path is not a regular file: '{path}'")

    if path.suffix.lower() != ".pdf":
        raise ValueError(f"File must be a PDF document, got '{path.suffix}': '{path.name}'")

    # 2. Validation: file size
    file_size = path.stat().st_size
    if file_size == 0:
        raise ValueError(f"PDF file is empty (0 bytes): '{path.name}'")

    # 3. Open document with PyMuPDF
    try:
        doc = pymupdf.open(str(path))
    except pymupdf.FileDataError as e:
        raise RuntimeError(f"Corrupted or invalid PDF format in '{path.name}': {str(e)}") from e
    except Exception as e:
        raise RuntimeError(f"Failed to open PDF '{path.name}': {str(e)}") from e

    try:
        total_pages = doc.page_count
        if total_pages == 0:
            raise ValueError(f"PDF document contains 0 pages: '{path.name}'")

        pages_data: List[Dict[str, Any]] = []
        pages_with_text = 0

        # 4. Extract text page by page preserving 1-indexed page numbers
        for page_index in range(total_pages):
            page_num = page_index + 1
            page = doc.load_page(page_index)
            text = page.get_text("text").strip()

            char_count = len(text)
            has_text = char_count > 0
            if has_text:
                pages_with_text += 1

            pages_data.append(
                {
                    "page_number": page_num,
                    "character_count": char_count,
                    "has_text": has_text,
                    "text": text,
                }
            )

        extracted_at = datetime.now(timezone.utc).isoformat()
        doc_title = title or path.stem.replace("_", " ")

        extraction_result: Dict[str, Any] = {
            "document_id": document_id,
            "title": doc_title,
            "financial_year": financial_year,
            "filename": path.name,
            "file_size_bytes": file_size,
            "total_pages": total_pages,
            "pages_with_text": pages_with_text,
            "extracted_at": extracted_at,
            "pages": pages_data,
        }

        # 5. Save structured JSON output
        if output_dir:
            out_path = Path(output_dir).resolve()
            out_path.mkdir(parents=True, exist_ok=True)
            json_file = out_path / f"{document_id}.json"
            with open(json_file, "w", encoding="utf-8") as f:
                json.dump(extraction_result, f, indent=2, ensure_ascii=False)
            extraction_result["output_file"] = str(json_file)

        return extraction_result

    finally:
        doc.close()
