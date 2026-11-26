"""Document manifest manager for BudgetIQ.

Maintains the verified collection manifest for official Union Budget documents
from FY 2017-18 through FY 2026-27, tracking download and extraction statuses.
"""

import json
import os
from pathlib import Path
from typing import Dict, Any, List, Optional
from datetime import datetime, timezone

BACKEND_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.getenv("BUDGETIQ_DATA_DIR", str(BACKEND_DIR / "data")))
MANIFEST_FILE = DATA_DIR / "document_manifest.json"

# Curated initial manifest of official Union Budget documents across FY 2017-18 through 2026-27.
# Verified against official archive pages at https://www.indiabudget.gov.in
INITIAL_MANIFEST: List[Dict[str, Any]] = [
    # --- FY 2026-27 (Full Budget) ---
    {
        "document_id": "key-2026-27",
        "financial_year": "2026-27",
        "budget_type": "full",
        "doc_type": "key_to_budget",
        "title": "Key to Budget Documents 2026-27",
        "verified_url": "https://www.indiabudget.gov.in/doc/Key_to_Budget_Document_2026.pdf",
        "local_filename": "Key_to_Budget_Document_2026.pdf",
        "download_status": "downloaded",
        "extraction_status": "completed",
        "notes": "Verified official record from Phase 3 extraction test.",
    },
    {
        "document_id": "bs-2026-27",
        "financial_year": "2026-27",
        "budget_type": "full",
        "doc_type": "budget_speech",
        "title": "Union Budget Speech 2026-27",
        "verified_url": "https://www.indiabudget.gov.in/doc/Budget_Speech.pdf",
        "local_filename": "Budget_Speech_2026-2027.pdf",
        "download_status": "pending",
        "extraction_status": "pending",
        "notes": "Official speech presented by the Finance Minister.",
    },
    {
        "document_id": "bag-2026-27",
        "financial_year": "2026-27",
        "budget_type": "full",
        "doc_type": "budget_at_a_glance",
        "title": "Budget at a Glance 2026-27",
        "verified_url": "https://www.indiabudget.gov.in/doc/Budget_at_Glance/budget_at_a_glance.pdf",
        "local_filename": "Budget_at_a_Glance_2026-27.pdf",
        "download_status": "pending",
        "extraction_status": "pending",
        "notes": "Key figures of receipts, expenditure, and deficits.",
    },
    {
        "document_id": "fb-2026-27",
        "financial_year": "2026-27",
        "budget_type": "full",
        "doc_type": "finance_bill",
        "title": "Finance Bill 2026-27",
        "verified_url": "https://www.indiabudget.gov.in/doc/Finance_Bill.pdf",
        "local_filename": "Finance_Bill_2026-27.pdf",
        "download_status": "pending",
        "extraction_status": "pending",
        "notes": "Proposed taxation changes and legislative amendments.",
    },
    {
        "document_id": "afs-2026-27",
        "financial_year": "2026-27",
        "budget_type": "full",
        "doc_type": "annual_financial_statement",
        "title": "Annual Financial Statement 2026-27",
        "verified_url": "https://www.indiabudget.gov.in/doc/AFS/allafs.pdf",
        "local_filename": "Annual_Financial_Statement_2026-27.pdf",
        "download_status": "pending",
        "extraction_status": "pending",
        "notes": "Mandated statement under Article 112.",
    },
    {
        "document_id": "rec-2026-27",
        "financial_year": "2026-27",
        "budget_type": "full",
        "doc_type": "receipt_budget",
        "title": "Receipt Budget 2026-27",
        "verified_url": "https://www.indiabudget.gov.in/doc/rec/allrec.pdf",
        "local_filename": "receipt_budget_2026_2027.pdf",
        "download_status": "pending",
        "extraction_status": "pending",
        "notes": "Detailed revenue and capital receipts breakdown.",
    },

    # --- FY 2025-26 (Full Budget) ---
    {
        "document_id": "bs-2025-26",
        "financial_year": "2025-26",
        "budget_type": "full",
        "doc_type": "budget_speech",
        "title": "Union Budget Speech 2025-26",
        "verified_url": "https://www.indiabudget.gov.in/budget2025-26/doc/Budget_Speech.pdf",
        "local_filename": "Budget_Speech_2025-26.pdf",
        "download_status": "pending",
        "extraction_status": "pending",
        "notes": "Official speech presented by the Finance Minister.",
    },
    {
        "document_id": "bag-2025-26",
        "financial_year": "2025-26",
        "budget_type": "full",
        "doc_type": "budget_at_a_glance",
        "title": "Budget at a Glance 2025-26",
        "verified_url": "https://www.indiabudget.gov.in/budget2025-26/doc/Budget_at_Glance/budget_at_a_glance.pdf",
        "local_filename": "budget_at_a_glance_2025-2026.pdf",
        "download_status": "pending",
        "extraction_status": "pending",
        "notes": "Summary budget indicators for FY 2025-26.",
    },
    {
        "document_id": "fb-2025-26",
        "financial_year": "2025-26",
        "budget_type": "full",
        "doc_type": "finance_bill",
        "title": "Finance Bill 2025-26",
        "verified_url": "https://www.indiabudget.gov.in/budget2025-26/doc/Finance_Bill.pdf",
        "local_filename": "Finance_Bill_2025-26.pdf",
        "download_status": "pending",
        "extraction_status": "pending",
        "notes": "Direct and indirect taxation provisions.",
    },
    {
        "document_id": "rec-2025-26",
        "financial_year": "2025-26",
        "budget_type": "full",
        "doc_type": "receipt_budget",
        "title": "Receipt Budget 2025-26",
        "verified_url": "https://www.indiabudget.gov.in/budget2025-26/doc/rec/allrec.pdf",
        "local_filename": "Receipt_Budget_2025-26.pdf",
        "download_status": "pending",
        "extraction_status": "pending",
        "notes": "Revenue and capital receipts statement.",
    },

    # --- FY 2024-25 (Full Budget - July 2024) ---
    {
        "document_id": "bs-2024-25",
        "financial_year": "2024-25",
        "budget_type": "full",
        "doc_type": "budget_speech",
        "title": "Union Budget Speech 2024-25 (Full Budget)",
        "verified_url": "https://www.indiabudget.gov.in/budget2024-25/doc/Budget_Speech.pdf",
        "local_filename": "Budget_Speech_2024-25.pdf",
        "download_status": "pending",
        "extraction_status": "pending",
        "notes": "Regular Union Budget speech presented in July 2024 post-elections.",
    },
    {
        "document_id": "bag-2024-25",
        "financial_year": "2024-25",
        "budget_type": "full",
        "doc_type": "budget_at_a_glance",
        "title": "Budget at a Glance 2024-25 (Full Budget)",
        "verified_url": "https://www.indiabudget.gov.in/budget2024-25/doc/Budget_at_Glance/budget_at_a_glance.pdf",
        "local_filename": "Budget at a Glance_2024_2025.pdf",
        "download_status": "pending",
        "extraction_status": "pending",
        "notes": "Full budget financial summary and macroeconomic ratios.",
    },
    {
        "document_id": "key-2024-25",
        "financial_year": "2024-25",
        "budget_type": "full",
        "doc_type": "key_to_budget",
        "title": "Key to Budget Documents 2024-25",
        "verified_url": "https://www.indiabudget.gov.in/budget2024-25/doc/Key_to_Budget_Document_2024.pdf",
        "local_filename": "Key_to_Budget_Document_2024.pdf",
        "download_status": "pending",
        "extraction_status": "pending",
        "notes": "Guide to documents presented with the July 2024 full budget.",
    },
    {
        "document_id": "fb-2024-25",
        "financial_year": "2024-25",
        "budget_type": "full",
        "doc_type": "finance_bill",
        "title": "Finance (No. 2) Bill 2024-25",
        "verified_url": "https://www.indiabudget.gov.in/budget2024-25/doc/Finance_Bill.pdf",
        "local_filename": "Finance_Bill_2024-25.pdf",
        "download_status": "pending",
        "extraction_status": "pending",
        "notes": "Finance (No. 2) Bill enacted in July 2024.",
    },

    # --- FY 2024-25 (Interim Budget - February 2024) ---
    {
        "document_id": "bs-2024-25-interim",
        "financial_year": "2024-25",
        "budget_type": "interim",
        "doc_type": "budget_speech",
        "title": "Interim Budget Speech 2024-25",
        "verified_url": "https://www.indiabudget.gov.in/budget2024-25(I)/doc/Budget_Speech.pdf",
        "local_filename": "Budget_Speech_2024-25_Interim.pdf",
        "download_status": "pending",
        "extraction_status": "pending",
        "notes": "Interim speech presented in February 2024 prior to General Elections.",
    },
    {
        "document_id": "fb-2024-25-interim",
        "financial_year": "2024-25",
        "budget_type": "interim",
        "doc_type": "finance_bill",
        "title": "Interim Finance Bill 2024-25",
        "verified_url": "https://www.indiabudget.gov.in/budget2024-25(I)/doc/Finance_Bill.pdf",
        "local_filename": "Finance_Bill_2024-25_Interim.pdf",
        "download_status": "pending",
        "extraction_status": "pending",
        "notes": "Interim Finance Bill passed in February 2024.",
    },

    # --- FY 2023-24 (Full Budget) ---
    {
        "document_id": "bs-2023-24",
        "financial_year": "2023-24",
        "budget_type": "full",
        "doc_type": "budget_speech",
        "title": "Union Budget Speech 2023-24",
        "verified_url": "https://www.indiabudget.gov.in/budget2023-24/doc/Budget_Speech.pdf",
        "local_filename": "Budget_Speech_2023_2024.pdf",
        "download_status": "pending",
        "extraction_status": "pending",
        "notes": "First budget of 'Amrit Kaal' presented in Feb 2023.",
    },
    {
        "document_id": "fb-2023-24",
        "financial_year": "2023-24",
        "budget_type": "full",
        "doc_type": "finance_bill",
        "title": "Finance Bill 2023-24",
        "verified_url": "https://www.indiabudget.gov.in/budget2023-24/doc/Finance_Bill.pdf",
        "local_filename": "Finance_Bill_2023-24.pdf",
        "download_status": "pending",
        "extraction_status": "pending",
        "notes": "Tax slabs reform and new tax regime defaults.",
    },

    # --- FY 2022-23 (Full Budget) ---
    {
        "document_id": "bs-2022-23",
        "financial_year": "2022-23",
        "budget_type": "full",
        "doc_type": "budget_speech",
        "title": "Union Budget Speech 2022-23",
        "verified_url": "https://www.indiabudget.gov.in/budget2022-23/doc/Budget_Speech.pdf",
        "local_filename": "Budget_Speech2022-2023pdf.pdf",
        "download_status": "pending",
        "extraction_status": "pending",
        "notes": "Budget speech with focus on PM GatiShakti.",
    },
    {
        "document_id": "bag-2022-23",
        "financial_year": "2022-23",
        "budget_type": "full",
        "doc_type": "budget_at_a_glance",
        "title": "Budget at a Glance 2022-23",
        "verified_url": "https://www.indiabudget.gov.in/budget2022-23/doc/Budget_at_Glance/budget_at_a_glance.pdf",
        "local_filename": "budget_at_a_glance2022_2023.pdf",
        "download_status": "pending",
        "extraction_status": "pending",
        "notes": "Key fiscal indicators and capital expenditure targets.",
    },

    # --- FY 2021-22 (Full Budget) ---
    {
        "document_id": "bs-2021-22",
        "financial_year": "2021-22",
        "budget_type": "full",
        "doc_type": "budget_speech",
        "title": "Union Budget Speech 2021-22",
        "verified_url": "https://www.indiabudget.gov.in/budget2021-22/doc/Budget_Speech.pdf",
        "local_filename": "Budget_Speech_2021-2022.pdf",
        "download_status": "pending",
        "extraction_status": "pending",
        "notes": "First paperless Union Budget speech delivered via tablet.",
    },
    {
        "document_id": "fb-2021-22",
        "financial_year": "2021-22",
        "budget_type": "full",
        "doc_type": "finance_bill",
        "title": "Finance Bill 2021-22",
        "verified_url": "https://www.indiabudget.gov.in/budget2021-22/doc/Finance_Bill.pdf",
        "local_filename": "Finance_Bill_2021-22.pdf",
        "download_status": "pending",
        "extraction_status": "pending",
        "notes": "Introduction of Agriculture Infrastructure and Development Cess.",
    },

    # --- FY 2020-21 (Full Budget) ---
    {
        "document_id": "bs-2020-21",
        "financial_year": "2020-21",
        "budget_type": "full",
        "doc_type": "budget_speech",
        "title": "Union Budget Speech 2020-21",
        "verified_url": "https://www.indiabudget.gov.in/budget2020-21/doc/Budget_Speech.pdf",
        "local_filename": "Budget_Speech_2020_2021.pdf",
        "download_status": "pending",
        "extraction_status": "pending",
        "notes": "Budget speech centered on Aspirational India and economic development.",
    },
    {
        "document_id": "fb-2020-21",
        "financial_year": "2020-21",
        "budget_type": "full",
        "doc_type": "finance_bill",
        "title": "Finance Bill 2020-21",
        "verified_url": "https://www.indiabudget.gov.in/budget2020-21/doc/Finance_Bill.pdf",
        "local_filename": "Finance_Bill_2020-21.pdf",
        "download_status": "pending",
        "extraction_status": "pending",
        "notes": "Abolition of Dividend Distribution Tax (DDT).",
    },

    # --- FY 2019-20 (Full Budget - July 2019) ---
    {
        "document_id": "bs-2019-20",
        "financial_year": "2019-20",
        "budget_type": "full",
        "doc_type": "budget_speech",
        "title": "Union Budget Speech 2019-20 (Full Budget)",
        "verified_url": "https://www.indiabudget.gov.in/budget2019-20/doc/Budget_Speech.pdf",
        "local_filename": "Budget_Speech_2019_2020.pdf",
        "download_status": "pending",
        "extraction_status": "pending",
        "notes": "First budget presented by Finance Minister Nirmala Sitharaman in July 2019.",
    },

    # --- FY 2019-20 (Interim Budget - February 2019) ---
    {
        "document_id": "bs-2019-20-interim",
        "financial_year": "2019-20",
        "budget_type": "interim",
        "doc_type": "budget_speech",
        "title": "Interim Budget Speech 2019-20",
        "verified_url": None,
        "local_filename": "Budget_Speech_2019-20_Interim.pdf",
        "download_status": "manual_required",
        "extraction_status": "pending",
        "notes": "Interim speech presented by Piyush Goyal (Feb 2019). Requires manual download from DEA archive.",
    },

    # --- FY 2018-19 (Full Budget) ---
    {
        "document_id": "bs-2018-19",
        "financial_year": "2018-19",
        "budget_type": "full",
        "doc_type": "budget_speech",
        "title": "Union Budget Speech 2018-19",
        "verified_url": "https://www.indiabudget.gov.in/budget2018-2019/ub2018-19/bs/bs.pdf",
        "local_filename": "budget_2018_2019.pdf",
        "download_status": "pending",
        "extraction_status": "pending",
        "notes": "Speech presented by Arun Jaitley introducing Ayushman Bharat.",
    },

    # --- FY 2017-18 (Full Budget) ---
    {
        "document_id": "bh-2017-18",
        "financial_year": "2017-18",
        "budget_type": "full",
        "doc_type": "budget_highlights",
        "title": "Budget Highlights 2017-18",
        "verified_url": "https://www.indiabudget.gov.in/budget2017-2018/ub2017-18/bh/bh1.pdf",
        "local_filename": "Budget_Highlights_2017-18.pdf",
        "download_status": "pending",
        "extraction_status": "pending",
        "notes": "Key highlights of the historic merged Railway and General Budget.",
    },
    {
        "document_id": "bs-2017-18",
        "financial_year": "2017-18",
        "budget_type": "full",
        "doc_type": "budget_speech",
        "title": "Union Budget Speech 2017-18",
        "verified_url": None,
        "local_filename": "bs_2017-2018.pdf",
        "download_status": "manual_required",
        "extraction_status": "pending",
        "notes": "First unified budget advancing presentation date to February 1. Requires manual download from DEA archive.",
    },
]


def get_manifest_path() -> Path:
    """Return absolute path to the manifest JSON file."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    return MANIFEST_FILE


def load_manifest() -> List[Dict[str, Any]]:
    """Load the document manifest from disk, initializing with verified manifest if absent."""
    manifest_path = get_manifest_path()
    if not manifest_path.exists():
        save_manifest(INITIAL_MANIFEST)
        return INITIAL_MANIFEST

    try:
        with open(manifest_path, "r", encoding="utf-8") as f:
            data = json.load(f)
            if isinstance(data, list) and len(data) > 0:
                return data
            save_manifest(INITIAL_MANIFEST)
            return INITIAL_MANIFEST
    except Exception:
        save_manifest(INITIAL_MANIFEST)
        return INITIAL_MANIFEST


def save_manifest(items: List[Dict[str, Any]]) -> None:
    """Save manifest items to JSON file."""
    manifest_path = get_manifest_path()
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(items, f, indent=2, ensure_ascii=False)


def get_manifest_entry(doc_id: str) -> Optional[Dict[str, Any]]:
    """Retrieve a single manifest record by its document ID."""
    manifest = load_manifest()
    for item in manifest:
        if item.get("document_id") == doc_id:
            return item
    return None


def update_manifest_entry(doc_id: str, updates: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Update fields of a specific manifest entry and persist changes."""
    manifest = load_manifest()
    for item in manifest:
        if item.get("document_id") == doc_id:
            item.update(updates)
            item["updated_at"] = datetime.now(timezone.utc).isoformat()
            save_manifest(manifest)
            return item
    return None


def filter_manifest(
    financial_year: Optional[str] = None,
    doc_type: Optional[str] = None,
    budget_type: Optional[str] = None,
    download_status: Optional[str] = None,
    extraction_status: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Filter manifest entries based on query criteria."""
    items = load_manifest()
    filtered: List[Dict[str, Any]] = []

    for item in items:
        if financial_year and item.get("financial_year") != financial_year:
            continue
        if doc_type and item.get("doc_type") != doc_type:
            continue
        if budget_type and item.get("budget_type") != budget_type:
            continue
        if download_status and item.get("download_status") != download_status:
            continue
        if extraction_status and item.get("extraction_status") != extraction_status:
            continue
        filtered.append(item)

    return filtered


def get_manifest_summary() -> Dict[str, Any]:
    """Calculate summary statistics for the document collection manifest."""
    items = load_manifest()

    total_docs = len(items)
    downloaded_count = sum(1 for d in items if d.get("download_status") == "downloaded")
    pending_download_count = sum(1 for d in items if d.get("download_status") == "pending")
    failed_download_count = sum(1 for d in items if d.get("download_status") == "failed")
    manual_required_count = sum(1 for d in items if d.get("download_status") == "manual_required")

    extracted_count = sum(1 for d in items if d.get("extraction_status") == "completed")
    pending_extract_count = sum(1 for d in items if d.get("extraction_status") == "pending")
    failed_extract_count = sum(1 for d in items if d.get("extraction_status") == "failed")

    years_map: Dict[str, Dict[str, int]] = {}
    for d in items:
        yr = d.get("financial_year", "Unknown")
        if yr not in years_map:
            years_map[yr] = {"total": 0, "downloaded": 0, "extracted": 0}
        years_map[yr]["total"] += 1
        if d.get("download_status") == "downloaded":
            years_map[yr]["downloaded"] += 1
        if d.get("extraction_status") == "completed":
            years_map[yr]["extracted"] += 1

    return {
        "total_documents": total_docs,
        "downloads": {
            "downloaded": downloaded_count,
            "pending": pending_download_count,
            "failed": failed_download_count,
            "manual_required": manual_required_count,
        },
        "extractions": {
            "completed": extracted_count,
            "pending": pending_extract_count,
            "failed": failed_extract_count,
        },
        "by_financial_year": years_map,
    }
