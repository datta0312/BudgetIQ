"""AI Evaluation Package for BudgetIQ.

Provides:
- Evaluation dataset loading, management, and ground-truth validation
- Implementation of the 5 key RAG metrics:
  1. Faithfulness
  2. Answer Relevancy
  3. Context Precision
  4. Context Recall
  5. Answer Correctness
- Evaluation runner orchestrating existing BudgetIQ RAG pipeline
- Comprehensive report generation and diagnostics
"""

from evaluation.evaluation_dataset import EvaluationTestCase, EvaluationDataset, QuestionType
from evaluation.evaluation_metrics import EvaluationMetricsCalculator, MetricResult, TestCaseEvaluation
from evaluation.evaluation_runner import EvaluationRunner
from evaluation.evaluation_report import EvaluationReportGenerator

__all__ = [
    "EvaluationTestCase",
    "EvaluationDataset",
    "QuestionType",
    "EvaluationMetricsCalculator",
    "MetricResult",
    "TestCaseEvaluation",
    "EvaluationRunner",
    "EvaluationReportGenerator",
]

