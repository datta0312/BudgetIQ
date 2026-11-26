"""Evaluation Dataset Manager for BudgetIQ AI Evals.

Manages benchmark test cases derived strictly from official Union Budget PDFs.
Ensures no invented figures, preserves source metadata (document ID, title, page numbers),
and supports multi-year question types:
- Factual (constitutional articles, policies, definitions)
- Expenditure (budget allocations, numbers, rupee amounts)
- Comparison (differences between funds, categories, or years)
- Insufficient Information (out-of-scope, historical years, or unavailable data)
"""

import json
import os
import logging
from enum import Enum
from pathlib import Path
from typing import List, Optional, Dict, Any
from pydantic import BaseModel, Field

logger = logging.getLogger("budgetiq.evaluation.dataset")

BACKEND_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.getenv("BUDGETIQ_DATA_DIR", str(BACKEND_DIR / "data")))
DEFAULT_DATASET_FILE = DATA_DIR / "evaluation_dataset.json"


class QuestionType(str, Enum):
    FACTUAL = "factual"
    EXPENDITURE = "expenditure"
    COMPARISON = "comparison"
    INSUFFICIENT_INFORMATION = "insufficient_information"


class EvaluationTestCase(BaseModel):
    """Pydantic model for a single evaluation benchmark test case."""

    id: str = Field(description="Unique identifier for the evaluation test case, e.g. 'eval-001'")
    question: str = Field(description="The query submitted to the RAG chatbot")
    reference_answer: str = Field(description="Ground truth answer derived strictly from official PDF documents")
    reference_contexts: List[str] = Field(default_factory=list, description="Ground truth text excerpts from the documents")
    financial_year: Optional[str] = Field(default=None, description="Financial year associated with the query, e.g. '2026-27'")
    document_title: Optional[str] = Field(default=None, description="Title of the source budget document")
    document_id: Optional[str] = Field(default=None, description="Unique identifier of the source document in the registry")
    page_numbers: List[int] = Field(default_factory=list, description="List of page numbers containing the reference information")
    question_type: str = Field(default="factual", description="Type: factual, expenditure, comparison, or insufficient_information")
    is_sufficient: bool = Field(default=True, description="Whether the available document collection contains sufficient data to answer")
    metadata: Dict[str, Any] = Field(default_factory=dict, description="Additional custom metadata for tracking and analysis")


class EvaluationDataset:
    """Manages loading, filtering, and summarizing the evaluation dataset."""

    def __init__(self, dataset_path: Optional[Path] = None):
        self.dataset_path = dataset_path or DEFAULT_DATASET_FILE
        self._test_cases: List[EvaluationTestCase] = []
        self.load()

    def load(self) -> List[EvaluationTestCase]:
        """Load evaluation test cases from the JSON file."""
        if not self.dataset_path.exists():
            logger.warning(f"Evaluation dataset file not found at {self.dataset_path}. Returning empty list.")
            self._test_cases = []
            return self._test_cases

        try:
            with open(self.dataset_path, "r", encoding="utf-8") as f:
                data = json.load(f)

            if isinstance(data, list):
                self._test_cases = [EvaluationTestCase(**item) for item in data]
            elif isinstance(data, dict) and "test_cases" in data:
                self._test_cases = [EvaluationTestCase(**item) for item in data["test_cases"]]
            else:
                logger.error(f"Unrecognized dataset format in {self.dataset_path}")
                self._test_cases = []

            logger.info(f"Loaded {len(self._test_cases)} evaluation test cases from {self.dataset_path}")
            return self._test_cases
        except Exception as e:
            logger.error(f"Failed to load evaluation dataset: {e}")
            self._test_cases = []
            return self._test_cases

    def get_all(self) -> List[EvaluationTestCase]:
        """Return all test cases."""
        return list(self._test_cases)

    def get_by_id(self, test_id: str) -> Optional[EvaluationTestCase]:
        """Retrieve a specific test case by ID."""
        for tc in self._test_cases:
            if tc.id == test_id:
                return tc
        return None

    def filter(
        self,
        question_types: Optional[List[str]] = None,
        financial_year: Optional[str] = None,
        is_sufficient: Optional[bool] = None,
        document_id: Optional[str] = None,
        limit: Optional[int] = None,
        test_ids: Optional[List[str]] = None,
    ) -> List[EvaluationTestCase]:
        """Filter test cases based on specified criteria."""
        results = self._test_cases

        if test_ids:
            target_ids = set(test_ids)
            results = [tc for tc in results if tc.id in target_ids]

        if question_types:
            target_types = {qt.lower().strip() for qt in question_types}
            results = [tc for tc in results if tc.question_type.lower() in target_types]

        if financial_year:
            results = [tc for tc in results if tc.financial_year == financial_year]

        if is_sufficient is not None:
            results = [tc for tc in results if tc.is_sufficient == is_sufficient]

        if document_id:
            results = [tc for tc in results if tc.document_id == document_id]

        if limit and limit > 0:
            results = results[:limit]

        return results

    def get_summary(self) -> Dict[str, Any]:
        """Generate high-level summary statistics of the evaluation dataset."""
        by_type: Dict[str, int] = {}
        by_year: Dict[str, int] = {}
        sufficient_count = 0
        insufficient_count = 0

        for tc in self._test_cases:
            q_type = tc.question_type
            by_type[q_type] = by_type.get(q_type, 0) + 1

            fy = tc.financial_year or "Unknown"
            by_year[fy] = by_year.get(fy, 0) + 1

            if tc.is_sufficient:
                sufficient_count += 1
            else:
                insufficient_count += 1

        return {
            "total_test_cases": len(self._test_cases),
            "sufficient_cases": sufficient_count,
            "insufficient_cases": insufficient_count,
            "breakdown_by_question_type": by_type,
            "breakdown_by_financial_year": by_year,
            "dataset_file": str(self.dataset_path),
        }

