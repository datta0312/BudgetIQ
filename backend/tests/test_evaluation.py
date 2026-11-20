"""Automated Test Suite for BudgetIQ AI Evaluations Module.

Tests:
- Dataset loading, filtering, and schema integrity
- All 5 evaluation metrics (Faithfulness, Relevancy, Precision, Recall, Correctness)
- Insufficient information and out-of-scope handling
- Evaluation runner and diagnostic reporting
- FastAPI evaluation endpoints (/evaluations/*)
"""

import os
import sys
import unittest
from pathlib import Path

# Add backend directory to path
BACKEND_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BACKEND_DIR))

from fastapi.testclient import TestClient
from main import app
from evaluation.evaluation_dataset import EvaluationDataset, EvaluationTestCase
from evaluation.evaluation_metrics import EvaluationMetricsCalculator, cosine_similarity
from evaluation.evaluation_runner import EvaluationRunner, EvaluationRunOptions
from evaluation.evaluation_report import EvaluationReportGenerator


class TestEvaluationModule(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app)
        cls.calculator = EvaluationMetricsCalculator()
        cls.dataset = EvaluationDataset()

    # -------------------------------------------------------------------------
    # 1. Dataset Integrity & Filtering Tests
    # -------------------------------------------------------------------------
    def test_dataset_contains_at_least_30_questions(self):
        cases = self.dataset.get_all()
        self.assertGreaterEqual(len(cases), 30)

    def test_dataset_test_cases_have_valid_metadata(self):
        for tc in self.dataset.get_all():
            self.assertTrue(tc.id.startswith("eval-"))
            self.assertTrue(len(tc.question) > 10)
            self.assertTrue(len(tc.reference_answer) > 10)
            self.assertIn(
                tc.question_type,
                ["factual", "expenditure", "comparison", "insufficient_information"],
            )
            if tc.is_sufficient:
                self.assertIsNotNone(tc.financial_year)
                self.assertIsNotNone(tc.document_title)
                self.assertGreaterEqual(len(tc.page_numbers), 1)
                self.assertGreaterEqual(len(tc.reference_contexts), 1)

    def test_dataset_filtering_by_type(self):
        factual_cases = self.dataset.filter(question_types=["factual"])
        self.assertGreater(len(factual_cases), 0)
        for tc in factual_cases:
            self.assertEqual(tc.question_type, "factual")

    def test_dataset_filtering_by_year(self):
        cases_2026 = self.dataset.filter(financial_year="2026-27")
        self.assertGreater(len(cases_2026), 0)
        for tc in cases_2026:
            self.assertEqual(tc.financial_year, "2026-27")

    def test_dataset_filtering_by_limit(self):
        limited = self.dataset.filter(limit=3)
        self.assertEqual(len(limited), 3)

    # -------------------------------------------------------------------------
    # 2. Metric 1: Faithfulness Tests
    # -------------------------------------------------------------------------
    def test_faithfulness_grounded_answer_scores_high(self):
        answer = "Under Article 112 of the Constitution, the Annual Financial Statement must be laid before Parliament."
        context = ["Article 112 of the Constitution mandates that the President shall lay before Parliament the Annual Financial Statement."]
        res = self.calculator.calculate_faithfulness(answer, context, is_sufficient=True)
        self.assertTrue(res.is_available)
        self.assertIsNotNone(res.score)
        self.assertGreaterEqual(res.score, 0.70)

    def test_faithfulness_insufficient_information_acknowledged_scores_1(self):
        answer = "The available official Union Budget documents do not contain enough information to answer this question."
        res = self.calculator.calculate_faithfulness(answer, [], is_sufficient=False)
        self.assertTrue(res.is_available)
        self.assertEqual(res.score, 1.0)

    def test_faithfulness_hallucinated_answer_on_unanswerable_query_scores_0(self):
        answer = "In 1991, the railway capital expenditure was exactly ₹45,000 crore."
        res = self.calculator.calculate_faithfulness(answer, [], is_sufficient=False)
        self.assertTrue(res.is_available)
        self.assertEqual(res.score, 0.0)

    # -------------------------------------------------------------------------
    # 3. Metric 2: Answer Relevancy Tests
    # -------------------------------------------------------------------------
    def test_answer_relevancy_direct_response_scores_high(self):
        q = "Which article mandates the Annual Financial Statement?"
        a = "Article 112 of the Constitution mandates the Annual Financial Statement."
        res = self.calculator.calculate_answer_relevancy(q, a, is_sufficient=True)
        self.assertTrue(res.is_available)
        self.assertGreaterEqual(res.score, 0.65)

    def test_answer_relevancy_empty_input_handled_gracefully(self):
        res = self.calculator.calculate_answer_relevancy("", "Some answer")
        self.assertFalse(res.is_available)
        self.assertIsNone(res.score)

    # -------------------------------------------------------------------------
    # 4. Metric 3: Context Precision Tests
    # -------------------------------------------------------------------------
    def test_context_precision_relevant_chunks_at_top_scores_high(self):
        q = "What is the Consolidated Fund of India?"
        retrieved = [
            "The Consolidated Fund of India draws existence from Article 266.",
            "Some unrelated text about tax forms.",
        ]
        ref = ["The Consolidated Fund of India draws existence from Article 266 of the Constitution."]
        res = self.calculator.calculate_context_precision(q, retrieved, ref, is_sufficient=True)
        self.assertTrue(res.is_available)
        self.assertGreaterEqual(res.score, 0.70)

    def test_context_precision_zero_chunks_scores_zero(self):
        res = self.calculator.calculate_context_precision("question", [], ["ref"], is_sufficient=True)
        self.assertEqual(res.score, 0.0)

    # -------------------------------------------------------------------------
    # 5. Metric 4: Context Recall Tests
    # -------------------------------------------------------------------------
    def test_context_recall_complete_coverage_scores_1(self):
        ref_ans = "The entire expenditure of ₹2 lakh crore was borne by the Central Government."
        ref_ctx = ["The entire expenditure of about ₹2 lakh crore under PMGKAY was borne by the Central Government."]
        ret_ctx = ["under PM Garib Kalyan Anna Yojana (PMGKAY). The entire expenditure of about ` 2 lakh crore will be borne by the Central Government."]
        res = self.calculator.calculate_context_recall(ref_ans, ref_ctx, ret_ctx, is_sufficient=True)
        self.assertTrue(res.is_available)
        self.assertGreaterEqual(res.score, 0.80)

    # -------------------------------------------------------------------------
    # 6. Metric 5: Answer Correctness Tests
    # -------------------------------------------------------------------------
    def test_answer_correctness_high_for_matching_figures(self):
        gen = "The expenditure under PMGKAY was about ₹2 lakh crore borne by the Central Government."
        ref = "The entire expenditure of about ₹2 lakh crore under PMGKAY was borne by the Central Government."
        res = self.calculator.calculate_answer_correctness(gen, ref, is_sufficient=True)
        self.assertTrue(res.is_available)
        self.assertGreaterEqual(res.score, 0.75)

    def test_answer_correctness_both_insufficient_scores_1(self):
        gen = "The available official Union Budget documents do not contain enough information to answer."
        ref = "The available official Union Budget documents do not contain enough information for this historical period."
        res = self.calculator.calculate_answer_correctness(gen, ref, is_sufficient=False)
        self.assertEqual(res.score, 1.0)

    # -------------------------------------------------------------------------
    # 7. Evaluation Runner & Report Generator Tests
    # -------------------------------------------------------------------------
    def test_evaluation_runner_batch_run_mock(self):
        runner = EvaluationRunner()
        opts = EvaluationRunOptions(sample_size=3, mock_chat_generation=True)
        report = runner.run_batch(options=opts)
        self.assertEqual(report.get("status"), "completed")
        self.assertEqual(report.get("total_evaluated"), 3)
        self.assertEqual(report.get("evaluation_mode"), "MOCK")
        self.assertTrue(report.get("is_simulated"))
        self.assertIsNotNone(report.get("simulation_notice"))
        self.assertEqual(report.get("execution_errors"), 0)
        self.assertEqual(report.get("successful_executions"), 3)
        self.assertIn("summary", report)
        self.assertIn("faithfulness", report["summary"])
        self.assertIn("answer_relevancy", report["summary"])
        self.assertIn("context_precision", report["summary"])
        self.assertIn("context_recall", report["summary"])
        self.assertIn("answer_correctness", report["summary"])

    def test_execution_error_handling_marks_error_explicitly(self):
        from unittest.mock import patch
        runner = EvaluationRunner()
        tc = self.dataset.get_by_id("eval-001")
        self.assertIsNotNone(tc)

        # Simulate RAG pipeline throwing an unhandled runtime error (e.g. Groq 429)
        with patch("services.chat_service.generate_rag_chat_response", side_effect=RuntimeError("Groq Rate Limit 429")):
            res = runner.run_single(tc, mock_chat_generation=False)

        self.assertEqual(res.execution_status, "error")
        self.assertFalse(res.passed)
        self.assertIsNone(res.average_score)
        self.assertIn("Groq Rate Limit 429", res.error_message)
        self.assertFalse(res.faithfulness.is_available)
        self.assertIsNone(res.faithfulness.score)
        self.assertIn("RAG Pipeline Execution Error", res.failure_reasons[0])

    def test_pass_fail_calculation_enforces_metric_floors(self):
        eval_result = self.calculator.evaluate_test_case(
            test_id="test-floor",
            question="What is the budget?",
            generated_answer="Totally unrelated text about soccer.",
            reference_answer="The Union Budget allocation is ₹40 lakh crore.",
            retrieved_contexts=["The budget allocation is ₹40 lakh crore."],
            reference_contexts=["The budget allocation is ₹40 lakh crore."],
            retrieved_sources=[],
            pass_threshold=0.65,
        )
        self.assertFalse(eval_result.passed)
        self.assertGreater(len(eval_result.failure_reasons), 0)

    def test_llm_evaluator_flag_initialization(self):
        calc_llm = EvaluationMetricsCalculator(use_llm_evaluator=True)
        self.assertTrue(calc_llm.use_llm_evaluator)
        calc_deterministic = EvaluationMetricsCalculator(use_llm_evaluator=False)
        self.assertFalse(calc_deterministic.use_llm_evaluator)

    def test_markdown_report_generation(self):
        generator = EvaluationReportGenerator()
        sample_report = {
            "run_id": "test_run_001",
            "timestamp": "2026-11-12T10:00:00Z",
            "total_duration_seconds": 2.5,
            "total_evaluated": 2,
            "passed_count": 2,
            "failed_count": 0,
            "pass_rate_percentage": 100.0,
            "summary": {
                "faithfulness": 0.95,
                "answer_relevancy": 0.88,
                "context_precision": 1.0,
                "context_recall": 0.90,
                "answer_correctness": 0.92,
            },
            "breakdown_by_question_type": {
                "factual": {"total": 2, "passed": 2, "failed": 0, "pass_rate_percentage": 100.0, "average_score": 0.93}
            },
            "failures": [],
        }
        md = generator.generate_markdown(sample_report)
        self.assertIn("# BudgetIQ AI Evaluation Report", md)
        self.assertIn("Faithfulness", md)
        self.assertIn("Answer Relevancy", md)

    # -------------------------------------------------------------------------
    # 8. API Endpoints Integration Tests
    # -------------------------------------------------------------------------
    def test_api_get_dataset(self):
        response = self.client.get("/evaluations/dataset")
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertIn("summary", data)
        self.assertIn("test_cases", data)
        self.assertGreaterEqual(data.get("returned_count", 0), 30)

    def test_api_run_evaluation_mock(self):
        response = self.client.post(
            "/evaluations/run",
            json={"sample_size": 2, "mock_chat_generation": True},
        )
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data.get("total_evaluated"), 2)
        self.assertIn("summary", data)

    def test_api_get_results(self):
        response = self.client.get("/evaluations/results")
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertIn("runs", data)

    def test_api_test_single_existing_case(self):
        response = self.client.post(
            "/evaluations/test-single",
            json={"test_id": "eval-001", "mock_chat_generation": True},
        )
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data.get("test_id"), "eval-001")
        self.assertIn("faithfulness", data)


if __name__ == "__main__":
    unittest.main()

