"""Evaluation Pipeline Runner for BudgetIQ.

Orchestrates the evaluation workflow:
1. Loads benchmark test cases from EvaluationDataset.
2. Passes each question through the existing BudgetIQ RAG pipeline (services.chat_service).
3. Gathers generated answers, retrieved chunks, and source metadata.
4. Computes the 5 core evaluation metrics (Faithfulness, Relevancy, Precision, Recall, Correctness).
5. Aggregates results, produces diagnostic summaries, and saves persistent JSON reports.

Reuses the existing retrieval and generation pipeline without code duplication.
Protects Groq API quotas with batch limits and optional dry-run/mock modes.
"""

import os
import time
import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Dict, Any, Optional
from pydantic import BaseModel, Field

from evaluation.evaluation_dataset import EvaluationDataset, EvaluationTestCase
from evaluation.evaluation_metrics import EvaluationMetricsCalculator, TestCaseEvaluation
from evaluation.evaluation_report import EvaluationReportGenerator

logger = logging.getLogger("budgetiq.evaluation.runner")

BACKEND_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.getenv("BUDGETIQ_DATA_DIR", str(BACKEND_DIR / "data")))
RESULTS_DIR = DATA_DIR / "evaluation_results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


class EvaluationRunOptions(BaseModel):
    """Configuration options for triggering an evaluation run."""

    sample_size: Optional[int] = Field(default=None, description="Maximum number of test cases to run (e.g., 5 for quick check)")
    question_types: Optional[List[str]] = Field(default=None, description="Filter by types: factual, expenditure, comparison, insufficient_information")
    financial_year: Optional[str] = Field(default=None, description="Filter by financial year")
    test_ids: Optional[List[str]] = Field(default=None, description="Specific test case IDs to run")
    top_k: int = Field(default=5, ge=1, le=10, description="Number of context chunks to retrieve (used when reranking is disabled)")
    pass_threshold: float = Field(default=0.65, ge=0.0, le=1.0, description="Minimum average score to mark a test case as passed")
    use_llm_evaluator: bool = Field(default=False, description="Use Groq LLM for claim-level verification")
    mock_chat_generation: bool = Field(default=False, description="Use mock responses for fast testing without consuming Groq quota")
    use_reranking: Optional[bool] = Field(default=None, description="Override reranking on/off for this run. None = use RERANKING_ENABLED from .env")
    use_cache: bool = Field(default=False, description="Whether to use response cache. Defaults to False so benchmarks measure genuine retrieval.")


class EvaluationRunner:
    """Coordinates and executes AI evaluations on the BudgetIQ RAG system."""

    def __init__(self, dataset_path: Optional[Path] = None, use_llm_evaluator: bool = False):
        self.dataset = EvaluationDataset(dataset_path)
        self.metrics_calculator = EvaluationMetricsCalculator(use_llm_evaluator=use_llm_evaluator)

    def run_single(
        self,
        test_case: EvaluationTestCase,
        top_k: int = 5,
        mock_chat_generation: bool = False,
        pass_threshold: float = 0.65,
        use_llm_evaluator: bool = False,
        use_reranking: Optional[bool] = None,
        use_cache: bool = False,
    ) -> TestCaseEvaluation:
        """Run evaluation on a single test case through the existing RAG pipeline."""
        start_time = time.perf_counter()
        evaluation_mode = "MOCK" if mock_chat_generation else "REAL"
        is_simulated = bool(mock_chat_generation)

        # Ensure metrics calculator uses the specified LLM judge setting
        self.metrics_calculator.use_llm_evaluator = use_llm_evaluator

        generated_answer = ""
        retrieved_sources: List[Dict[str, Any]] = []
        retrieved_contexts: List[str] = []

        try:
            if mock_chat_generation:
                # Fast mock path for unit testing and offline environments
                # Clearly marked as simulated to prevent confusion with genuine benchmarks
                if not test_case.is_sufficient:
                    generated_answer = (
                        f"[SIMULATED MOCK RESPONSE - UI TEST ONLY] The available official Union Budget documents "
                        f"do not contain enough information to answer your question for financial year {test_case.financial_year}. "
                        "Please ask about areas covered in the official budget documents."
                    )
                    retrieved_sources = []
                    retrieved_contexts = []
                else:
                    # Provide simulated response labeled as synthetic test
                    simulated_chunks = []
                    for ctx in test_case.reference_contexts:
                        simulated_chunks.append({
                            "doc": test_case.document_title or "Budget Document",
                            "year": test_case.financial_year,
                            "page": f"Page {test_case.page_numbers[0]}" if test_case.page_numbers else "Section",
                            "page_number": test_case.page_numbers[0] if test_case.page_numbers else None,
                            "excerpt": ctx[:280] + ("…" if len(ctx) > 280 else ""),
                            "text": ctx,
                            "similarity_score": 0.88,
                        })
                    retrieved_sources = simulated_chunks
                    retrieved_contexts = list(test_case.reference_contexts)
                    generated_answer = f"[SIMULATED MOCK RESPONSE - UI TEST ONLY] {test_case.reference_answer}"
            else:
                # Real execution through existing RAG pipeline (services.chat_service)
                from services.chat_service import generate_rag_chat_response

                rag_res = generate_rag_chat_response(
                    question=test_case.question,
                    financial_year=test_case.financial_year if test_case.is_sufficient else None,
                    top_k=top_k,
                    use_reranking=use_reranking,
                    use_cache=use_cache,
                )
                generated_answer = rag_res.get("answer", "")
                retrieved_sources = rag_res.get("sources", [])
                # Collect full chunk text whenever available, falling back to excerpt
                retrieved_contexts = [
                    s.get("text") or s.get("excerpt") or ""
                    for s in retrieved_sources
                    if s.get("text") or s.get("excerpt")
                ]

        except Exception as e:
            logger.error(f"Error executing RAG pipeline for test {test_case.id}: {e}")
            latency = time.perf_counter() - start_time
            # Return explicit execution error without fabricating artificial metric scores
            return self.metrics_calculator.create_execution_error_result(
                test_case_id=test_case.id,
                question=test_case.question,
                error_message=str(e),
                financial_year=test_case.financial_year,
                question_type=test_case.question_type,
                is_sufficient=test_case.is_sufficient,
                evaluation_mode=evaluation_mode,
                is_simulated=is_simulated,
                latency_seconds=latency,
            )

        latency = time.perf_counter() - start_time

        # Calculate all 5 metrics for successful RAG execution
        eval_result = self.metrics_calculator.evaluate_test_case(
            test_id=test_case.id,
            question=test_case.question,
            generated_answer=generated_answer,
            reference_answer=test_case.reference_answer,
            retrieved_contexts=retrieved_contexts,
            reference_contexts=test_case.reference_contexts,
            retrieved_sources=retrieved_sources,
            financial_year=test_case.financial_year,
            question_type=test_case.question_type,
            is_sufficient=test_case.is_sufficient,
            latency_seconds=latency,
            pass_threshold=pass_threshold,
            execution_status="success",
            error_message=None,
            evaluation_mode=evaluation_mode,
            is_simulated=is_simulated,
        )

        return eval_result

    def run_batch(self, options: Optional[EvaluationRunOptions] = None) -> Dict[str, Any]:
        """Execute evaluation over all matching benchmark test cases."""
        opts = options or EvaluationRunOptions()
        run_id = f"run_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}"
        start_time = time.perf_counter()

        # Wire LLM evaluator if requested
        self.metrics_calculator.use_llm_evaluator = opts.use_llm_evaluator

        # Filter test cases based on options
        cases = self.dataset.filter(
            question_types=opts.question_types,
            financial_year=opts.financial_year,
            test_ids=opts.test_ids,
            limit=opts.sample_size,
        )

        mode_str = "MOCK" if opts.mock_chat_generation else "REAL"

        if not cases:
            return {
                "run_id": run_id,
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "status": "empty",
                "evaluation_mode": mode_str,
                "is_simulated": opts.mock_chat_generation,
                "message": "No test cases matched the specified filter criteria.",
                "total_evaluated": 0,
                "successful_executions": 0,
                "execution_errors": 0,
                "passed_count": 0,
                "failed_count": 0,
                "summary": {},
                "test_results": [],
            }

        logger.info(f"Starting [{mode_str}] evaluation run '{run_id}' with {len(cases)} test cases...")

        test_results: List[TestCaseEvaluation] = []
        for idx, tc in enumerate(cases, start=1):
            logger.info(f"Evaluating [{idx}/{len(cases)}] {tc.id}: '{tc.question[:50]}...'")
            res = self.run_single(
                test_case=tc,
                top_k=opts.top_k,
                mock_chat_generation=opts.mock_chat_generation,
                pass_threshold=opts.pass_threshold,
                use_llm_evaluator=opts.use_llm_evaluator,
                use_reranking=opts.use_reranking,
                use_cache=opts.use_cache,
            )
            test_results.append(res)

            if not opts.mock_chat_generation:
                from local_onnx import is_onnx_backend, release_session
                if is_onnx_backend():
                    release_session()

            # Brief pause between live LLM calls to respect Groq rate limits
            if not opts.mock_chat_generation and idx < len(cases):
                time.sleep(1.0)

        total_duration = time.perf_counter() - start_time

        # Compile final structured report
        report_generator = EvaluationReportGenerator()
        report = report_generator.generate_report(
            run_id=run_id,
            test_results=test_results,
            total_duration_seconds=total_duration,
            options=opts.model_dump(),
        )

        # Save report to persistent results directory
        out_file = RESULTS_DIR / f"{run_id}.json"
        try:
            with open(out_file, "w", encoding="utf-8") as f:
                json.dump(report, f, indent=2, ensure_ascii=False)
            logger.info(f"Saved evaluation report to {out_file}")
        except Exception as e:
            logger.error(f"Failed to save evaluation report to {out_file}: {e}")

        return report

    def list_previous_runs(self, limit: int = 20) -> List[Dict[str, Any]]:
        """List previously saved evaluation runs with summary scores."""
        runs = []
        if not RESULTS_DIR.exists():
            return runs

        for f in sorted(RESULTS_DIR.glob("run_*.json"), reverse=True):
            try:
                with open(f, "r", encoding="utf-8") as fp:
                    data = json.load(fp)
                runs.append({
                    "run_id": data.get("run_id", f.stem),
                    "timestamp": data.get("timestamp"),
                    "evaluation_mode": data.get("evaluation_mode", "MOCK" if data.get("is_simulated") else "REAL"),
                    "is_simulated": data.get("is_simulated", False),
                    "total_evaluated": data.get("total_evaluated", 0),
                    "successful_executions": data.get("successful_executions", data.get("total_evaluated", 0)),
                    "execution_errors": data.get("execution_errors", 0),
                    "passed_count": data.get("passed_count", 0),
                    "failed_count": data.get("failed_count", 0),
                    "pass_rate_percentage": data.get("pass_rate_percentage", 0.0),
                    "average_faithfulness": data.get("summary", {}).get("faithfulness"),
                    "average_relevancy": data.get("summary", {}).get("answer_relevancy"),
                    "average_precision": data.get("summary", {}).get("context_precision"),
                    "average_recall": data.get("summary", {}).get("context_recall"),
                    "average_correctness": data.get("summary", {}).get("answer_correctness"),
                    "total_duration_seconds": data.get("total_duration_seconds", 0.0),
                })
                if len(runs) >= limit:
                    break
            except Exception as e:
                logger.warning(f"Could not read previous run file {f}: {e}")

        return runs

    def get_run_by_id(self, run_id: str) -> Optional[Dict[str, Any]]:
        """Retrieve full details of a specific previous evaluation run."""
        clean_id = Path(run_id).name
        target = RESULTS_DIR / f"{clean_id}.json"
        if not target.exists():
            target = RESULTS_DIR / clean_id
        if not target.exists():
            return None

        try:
            with open(target, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception as e:
            logger.error(f"Failed reading run report {target}: {e}")
            return None


def run_evaluation_job(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Subprocess entrypoint for batch evaluations without importing FastAPI main app."""
    runner = EvaluationRunner()
    opts = EvaluationRunOptions(**payload)
    return runner.run_batch(options=opts)


def run_single_evaluation_job(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Subprocess entrypoint for single-case evaluation without importing FastAPI main app."""
    runner = EvaluationRunner()
    test_id = payload.get("test_id")
    if test_id:
        tc = runner.dataset.get_by_id(test_id)
        if not tc:
            raise LookupError(f"Test case '{test_id}' not found in dataset.")
    else:
        question = payload.get("question")
        if not question:
            raise ValueError("Either 'test_id' or 'question' must be provided.")
        tc = EvaluationTestCase(
            id=f"adhoc-{int(time.time())}",
            question=question,
            reference_answer=payload.get("reference_answer") or question,
            reference_contexts=payload.get("reference_contexts") or [],
            financial_year=payload.get("financial_year"),
            question_type="factual",
            is_sufficient=True,
        )
    res = runner.run_single(
        test_case=tc,
        top_k=payload.get("top_k", 5),
        mock_chat_generation=bool(payload.get("mock_chat_generation", False)),
    )
    return res.model_dump()

