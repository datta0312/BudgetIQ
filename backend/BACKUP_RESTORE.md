# BudgetIQ Persistent Data Backup & Restoration Guide

## Overview
BudgetIQ stores its persistent RAG state in `backend/data/`:
- `chroma_db/`: Persistent ChromaDB database containing embeddings and indexed chunk records.
- `chunks/`: Processed JSON files containing structured chunks and metadata.
- `extracted/`: Extracted text from official PDFs.
- `documents/`: Original official Indian Union Budget PDF documents.
- `document_manifest.json`: Canonical multi-year collection manifest (FY 2017–18 through FY 2026–27).
- `document_registry.json`: Registry of downloaded documents and extraction statuses.

---

## 1. Creating a Backup

Run the automated backup command:
```bash
cd backend
python backup_restore.py backup
```
Or specify a custom destination:
```bash
python backup_restore.py backup --output /path/to/backup.tar.gz
```
The command generates a timestamped `.tar.gz` archive containing all persistent data, computes its SHA-256 checksum, and saves it in `backend/backups/`.

---

## 2. Restoring from a Backup

To restore data from an existing backup archive:
```bash
cd backend
python backup_restore.py restore --input backups/budgetiq_data_backup_<timestamp>.tar.gz
```
Use `--force` to skip the interactive confirmation prompt:
```bash
python backup_restore.py restore --input backups/budgetiq_data_backup_<timestamp>.tar.gz --force
```
The utility validates archive paths to prevent path traversal, extracts all files, and automatically runs storage verification.

---

## 3. Verifying Storage Integrity

To verify that the ChromaDB record count matches the chunk files on disk without modifying anything:
```bash
cd backend
python backup_restore.py verify
```
Expected output:
```
=== BudgetIQ Storage Integrity Verification ===
  [OK] ChromaDB directory exists at chroma_db
  [OK] Chunks directory exists at chunks
  [OK] Documents directory exists at documents
  Total chunk JSON files: 17
  Total chunks on disk: 2636
  [OK] ChromaDB collection 'budgetiq_chunks' found with 2636 records.
  [OK] ChromaDB records match disk chunks perfectly (2636).
```
