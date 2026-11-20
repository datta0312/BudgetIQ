"""Evaluation Report Generator for BudgetIQ AI Evals.

Produces structured evaluation summaries:
- Metric averages across the 5 dimensions:
  1. Faithfulness (0.0 - 1.0)
  2. Answer Relevancy (0.0 - 1.0)
  3. Context Precision (0.0 - 1.0)
  4. Context Recall (0.0 - 1.0)
  5. Answer Correctness (0.0 - 1.0)
- Pass / Fail breakdowns and overall pass rate percentage
- Question-type breakdowns (factual, expenditure, comparison, insufficient info)
- Individual test case results with source citations
- Diagnostics detailing why any test case failed
- Markdown export for documentation and audit reports
"""

from datetime import datetime, timezone
from typing import List, Dict, Any, Optional
from evaluation.evaluation_metrics import TestCaseEvaluation


class EvaluationReportGenerator:
    """Generates structured JSON and Markdown reports from evaluation results."""

    METRIC_EXPLANATIONS = {
        "faithfulness": (
            "Measures whether claims in the generated answer are grounded in the retrieved document context. "
            "A high score (>= 0.70) indicates answers are factually supported without hallucination."
        ),
        "answer_relevancy": (
            "Measures whether the generated answer directly addresses the user's question. "
            "Penalizes redundant, tangential, or evasive responses."
        ),
        "context_precision": (
            "Measures whether the relevant chunks are ranked higher in the retrieved context (Mean Average Precision). "
            "A high score indicates the most informative chunks are prioritized at top ranks."
        ),
        "context_recall": (
            "Measures whether the retrieved context contains all the key facts present in the reference answer. "
            "A high score indicates complete information retrieval without omissions."
        ),
        "answer_correctness": (
            "Measures the factual accuracy and semantic similarity of the generated answer compared to ground truth. "
            "Evaluates numeric accuracy, scheme names, and conceptual alignment."
        ),
    }

    def generate_report(
        self,
        run_id: str,
        test_results: List[TestCaseEvaluation],
        total_duration_seconds: float = 0.0,
        options: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Compile a comprehensive evaluation report."""
        opts = options or {}
        total = len(test_results)
        passed_count = sum(1 for tr in test_results if tr.passed)
        failed_count = total - passed_count
        pass_rate = round((passed_count / total * 100), 1) if total > 0 else 0.0

        # Audit: Explicit distinction between genuine evaluation and mock/simulated testing
        is_simulated = bool(opts.get("mock_chat_generation") or any(getattr(tr, "is_simulated", False) for tr in test_results))
        evaluation_mode = "MOCK" if is_simulated else "REAL"

        # Audit: Explicitly separate RAG execution errors from genuine evaluation failures
        execution_errors_list = []
        for tr in test_results:
            if getattr(tr, "execution_status", "success") != "success":
                execution_errors_list.append({
                    "test_id": tr.test_id,
                    "question": tr.question,
                    "error_message": getattr(tr, "error_message", "Unknown execution failure"),
                })
        execution_errors = len(execution_errors_list)
        successful_executions = total - execution_errors

        # Compute metric averages (ignoring unavailable/None values and execution errors)
        def calc_mean(metric_name: str) -> Optional[float]:
            scores = []
            for tr in test_results:
                if getattr(tr, "execution_status", "success") == "success":
                    m = getattr(tr, metric_name, None)
                    if m and m.is_available and m.score is not None:
                        scores.append(m.score)
            return round(sum(scores) / len(scores), 4) if scores else None

        avg_faithfulness = calc_mean("faithfulness")
        avg_relevancy = calc_mean("answer_relevancy")
        avg_precision = calc_mean("context_precision")
        avg_recall = calc_mean("context_recall")
        avg_correctness = calc_mean("answer_correctness")

        # Question type breakdown
        by_type: Dict[str, Dict[str, Any]] = {}
        for tr in test_results:
            q_type = tr.question_type or "factual"
            if q_type not in by_type:
                by_type[q_type] = {"total": 0, "passed": 0, "failed": 0, "avg_score_sum": 0.0, "scores": []}
            by_type[q_type]["total"] += 1
            if tr.passed:
                by_type[q_type]["passed"] += 1
            else:
                by_type[q_type]["failed"] += 1
            if tr.average_score is not None:
                by_type[q_type]["scores"].append(tr.average_score)

        type_breakdown = {}
        for q_type, stats in by_type.items():
            avg_type_score = round(sum(stats["scores"]) / len(stats["scores"]), 4) if stats["scores"] else None
            type_breakdown[q_type] = {
                "total": stats["total"],
                "passed": stats["passed"],
                "failed": stats["failed"],
                "pass_rate_percentage": round(stats["passed"] / stats["total"] * 100, 1) if stats["total"] > 0 else 0.0,
                "average_score": avg_type_score,
            }

        # Collect failed test cases with specific failure reasons
        failures = []
        for tr in test_results:
            if not tr.passed:
                failures.append({
                    "test_id": tr.test_id,
                    "question": tr.question,
                    "question_type": tr.question_type,
                    "financial_year": tr.financial_year,
                    "execution_status": getattr(tr, "execution_status", "success"),
                    "error_message": getattr(tr, "error_message", None),
                    "average_score": tr.average_score,
                    "failure_reasons": tr.failure_reasons,
                    "scores": {
                        "faithfulness": tr.faithfulness.score if tr.faithfulness else None,
                        "answer_relevancy": tr.answer_relevancy.score if tr.answer_relevancy else None,
                        "context_precision": tr.context_precision.score if tr.context_precision else None,
                        "context_recall": tr.context_recall.score if tr.context_recall else None,
                        "answer_correctness": tr.answer_correctness.score if tr.answer_correctness else None,
                    },
                })

        # Serialize individual test case details
        serialized_cases = [tr.model_dump() for tr in test_results]

        report = {
            "run_id": run_id,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "status": "completed",
            "evaluation_mode": evaluation_mode,  # REAL or MOCK
            "is_simulated": is_simulated,
            "simulation_notice": (
                "SIMULATED EVALUATION: Results generated in mock mode for UI testing without live LLM inference. Not an official benchmark."
                if is_simulated else None
            ),
            "total_evaluated": total,
            "successful_executions": successful_executions,
            "execution_errors": execution_errors,
            "passed_count": passed_count,
            "failed_count": failed_count,
            "pass_rate_percentage": pass_rate,
            "total_duration_seconds": round(total_duration_seconds, 2),
            "summary": {
                "faithfulness": avg_faithfulness,
                "answer_relevancy": avg_relevancy,
                "context_precision": avg_precision,
                "context_recall": avg_recall,
                "answer_correctness": avg_correctness,
            },
            "metric_explanations": self.METRIC_EXPLANATIONS,
            "breakdown_by_question_type": type_breakdown,
            "execution_errors_list": execution_errors_list,
            "failures": failures,
            "test_results": serialized_cases,
            "options": opts,
        }

        return report

    def generate_markdown(self, report: Dict[str, Any]) -> str:
        """Render evaluation report as clean GitHub Flavored Markdown."""
        summary = report.get("summary", {})
        total = report.get("total_evaluated", 0)
        successful = report.get("successful_executions", total)
        errors = report.get("execution_errors", 0)
        passed = report.get("passed_count", 0)
        failed = report.get("failed_count", 0)
        pass_rate = report.get("pass_rate_percentage", 0.0)
        mode = report.get("evaluation_mode", "REAL")
        is_sim = report.get("is_simulated", False)

        mode_badge = "⚠️ SIMULATED / MOCK RUN (UI Testing Only)" if is_sim else "🛡️ REAL RAG BENCHMARK (Live ChromaDB & Groq)"

        lines = [
            f"# BudgetIQ AI Evaluation Report — `{report.get('run_id')}`",
            "",
            f"**Evaluation Mode**: `{mode}` — {mode_badge}  ",
            f"**Timestamp**: {report.get('timestamp')}  ",
            f"**Duration**: {report.get('total_duration_seconds', 0.0)}s  ",
            f"**RAG Executions**: {successful}/{total} Successful ({errors} Errors)  ",
            f"**Benchmark Status**: {'PASS' if pass_rate >= 75.0 else 'WARN'} ({passed}/{total} Passed, {pass_rate}%)",
            "",
        ]

        if is_sim:
            lines.extend([
                "> ⚠️ **SIMULATION NOTICE**: This run was executed with simulated responses for pipeline/UI testing.",
                "> Do not use these scores as official production benchmarks.",
                "",
            ])

        lines.extend([
            "## 1. Executive Summary & Core Metrics",
            "",
            "| Metric | Average Score | Target | Status | Description |",
            "| :--- | :---: | :---: | :---: | :--- |",
            f"| **Faithfulness** | `{summary.get('faithfulness', 'N/A')}` | >= 0.70 | {'✅ PASS' if (summary.get('faithfulness') or 0) >= 0.70 else '⚠️ LOW'} | Grounding in retrieved context without hallucination |",
            f"| **Answer Relevancy** | `{summary.get('answer_relevancy', 'N/A')}` | >= 0.70 | {'✅ PASS' if (summary.get('answer_relevancy') or 0) >= 0.70 else '⚠️ LOW'} | Directness in answering the user question |",
            f"| **Context Precision** | `{summary.get('context_precision', 'N/A')}` | >= 0.60 | {'✅ PASS' if (summary.get('context_precision') or 0) >= 0.60 else '⚠️ LOW'} | Ranking quality of retrieved chunks (MAP) |",
            f"| **Context Recall** | `{summary.get('context_recall', 'N/A')}` | >= 0.60 | {'✅ PASS' if (summary.get('context_recall') or 0) >= 0.60 else '⚠️ LOW'} | Retrieval coverage of ground truth reference facts |",
            f"| **Answer Correctness** | `{summary.get('answer_correctness', 'N/A')}` | >= 0.70 | {'✅ PASS' if (summary.get('answer_correctness') or 0) >= 0.70 else '⚠️ LOW'} | Semantic & factual alignment with reference answer |",
            "",
            "## 2. Breakdown by Question Type",
            "",
            "| Question Type | Evaluated | Passed | Failed | Pass Rate | Avg Score |",
            "| :--- | :---: | :---: | :---: | :---: | :---: |",
        ])

        for q_type, s in report.get("breakdown_by_question_type", {}).items():
            lines.append(
                f"| `{q_type}` | {s.get('total')} | {s.get('passed')} | {s.get('failed')} | {s.get('pass_rate_percentage')}% | `{s.get('average_score', 'N/A')}` |"
            )

        if report.get("execution_errors_list"):
            lines.extend([
                "",
                "## 3. RAG Pipeline Execution Errors",
                "",
            ])
            for err in report.get("execution_errors_list", []):
                lines.extend([
                    f"- ❌ **`{err.get('test_id')}`**: {err.get('question')}",
                    f"  - **Error Detail**: `{err.get('error_message')}`",
                ])

        lines.extend([
            "",
            "## 4. Failed Test Cases & Root Cause Analysis",
            "",
        ])

        failures = report.get("failures", [])
        if not failures:
            lines.append("🎉 All evaluated test cases passed the target accuracy and grounding thresholds.")
        else:
            for f in failures:
                lines.extend([
                    f"### `{f.get('test_id')}`: {f.get('question')}",
                    f"- **Type**: `{f.get('question_type')}` | **Year**: `{f.get('financial_year')}` | **Avg Score**: `{f.get('average_score')}`",
                    "- **Identified Deficiencies**:",
                ])
                for r in f.get("failure_reasons", []):
                    lines.append(f"  - ⚠️ {r}")
                lines.append("")

        return "\n".join(lines)

