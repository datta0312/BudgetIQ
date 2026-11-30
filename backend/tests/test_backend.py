"""Comprehensive Automated Test Suite for BudgetIQ Backend.

Uses standard Python unittest and FastAPI TestClient.
Mocks external Groq LLM calls to prevent external API quota consumption
while rigorously testing:
- All route handlers and responses
- Input validation and schema constraints
- Security & Path traversal protection
- Filter sanitization (e.g. 'All Years')
- RAG context assembly, prompt construction, and chunk ID scrubbing
- Error response handling (400, 404, 422, 503)
"""

import os
import sys
import unittest
from unittest.mock import MagicMock, patch
from pathlib import Path

# Ensure backend root is on sys.path
BACKEND_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BACKEND_DIR))

from fastapi.testclient import TestClient
from main import app
from schemas import ChatRequest, ExtractTextRequest, VectorSearchRequest
from services.chat_service import generate_rag_chat_response


class TestBudgetIQAPI(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app)

    # 1. Health and Root Redirect Tests
    def test_root_redirects_to_docs(self):
        response = self.client.get("/", follow_redirects=False)
        self.assertIn(response.status_code, (307, 308))
        self.assertIn("/docs", response.headers.get("location", ""))

    def test_health_check_returns_200(self):
        response = self.client.get("/health")
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data.get("status"), "healthy")

    # 2. Manifest and Collection Endpoints
    def test_manifest_returns_items(self):
        response = self.client.get("/manifest")
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertIn("items", data)
        self.assertGreater(data.get("count", 0), 0)

    def test_manifest_filter_by_year(self):
        response = self.client.get("/manifest?financial_year=2026-27")
        self.assertEqual(response.status_code, 200)
        data = response.json()
        for item in data.get("items", []):
            self.assertEqual(item.get("financial_year"), "2026-27")

    def test_manifest_summary_structure(self):
        response = self.client.get("/manifest/summary")
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertIn("total_documents", data)
        self.assertIn("downloads", data)
        self.assertIn("extractions", data)
        self.assertIn("by_financial_year", data)

    # 3. Document Registry and PDF Serving
    def test_get_documents_registry(self):
        response = self.client.get("/documents")
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertIn("documents", data)

    def test_get_document_by_id_success(self):
        response = self.client.get("/documents/key-2026-27")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json().get("document_id"), "key-2026-27")

    def test_get_document_by_id_not_found(self):
        response = self.client.get("/documents/non-existent-doc-id-xyz")
        self.assertEqual(response.status_code, 404)

    def test_get_document_pdf_path_traversal_blocked(self):
        # Explicit path traversal patterns should be rejected with HTTP 400
        response = self.client.get("/documents/..%2F..%2Fmain.py/pdf")
        self.assertIn(response.status_code, (400, 404))

        response2 = self.client.get("/documents/....//etc/passwd/pdf")
        self.assertIn(response2.status_code, (400, 404))

    def test_extract_text_request_validation(self):
        # Empty filename rejected
        response = self.client.post("/documents/extract", json={"filename": ""})
        self.assertEqual(response.status_code, 422)

        # Path traversal in filename rejected
        response2 = self.client.post("/documents/extract", json={"filename": "../../../main.py"})
        self.assertEqual(response2.status_code, 422)

        # Non-pdf extension rejected
        response3 = self.client.post("/documents/extract", json={"filename": "document.txt"})
        self.assertEqual(response3.status_code, 422)

    # 4. Vector Store Operations
    def test_vector_store_stats(self):
        response = self.client.get("/vector-store/stats")
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data.get("status"), "ready")
        self.assertEqual(data.get("collection_name"), "budgetiq_chunks")
        self.assertGreater(data.get("total_records", 0), 0)

    def test_vector_search_validation(self):
        # Empty question rejected
        response = self.client.post("/vector-store/search", json={"question": "   "})
        self.assertEqual(response.status_code, 422)

        # Overly long question rejected (>1000 characters)
        response2 = self.client.post("/vector-store/search", json={"question": "a" * 1001})
        self.assertEqual(response2.status_code, 422)

    def test_vector_search_filter_sanitization(self):
        # "All Years" should be sanitized to None (no filter)
        response = self.client.post(
            "/vector-store/search",
            json={"question": "capital expenditure", "financial_year": "All Years", "top_k": 3},
        )
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertIsNone(data.get("financial_year_filter"))
        self.assertGreaterEqual(len(data.get("results", [])), 1)

    # 5. RAG Chat Endpoint (with Mocked Groq LLM to protect quota)
    @patch("services.chat_service.get_groq_config")
    def test_chat_empty_question_rejected(self, mock_groq_config):
        mock_groq_config.return_value = ("fake_key_12345", "test-model")
        response = self.client.post("/chat", json={"question": "   "})
        self.assertEqual(response.status_code, 400)

    @patch("services.chat_service.get_groq_config")
    def test_chat_overly_long_question_rejected(self, mock_groq_config):
        mock_groq_config.return_value = ("fake_key_12345", "test-model")
        response = self.client.post("/chat", json={"question": "x" * 1001})
        self.assertEqual(response.status_code, 422)

    def test_chat_unavailable_financial_year_graceful_answer(self):
        # Testing unavailable year directly produces factual notice without calling LLM
        response = self.client.post(
            "/chat",
            json={"question": "What are the scheme allocations?", "financial_year": "1991-92"},
        )
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertIn("do not contain enough information", data.get("answer", "").lower())
        self.assertEqual(len(data.get("sources", [])), 0)

    @patch("services.chat_service.get_groq_config")
    def test_chat_successful_rag_response_with_mocked_llm(self, mock_groq_config):
        mock_groq_config.return_value = ("fake_key_12345", "qwen/qwen3.8-27b")

        # Mock Groq client and completion
        mock_choice = MagicMock()
        mock_choice.message.content = (
            "Effective Capital Expenditure is ₹11 lakh crore (bs-2026-27-c0001). "
            "Source: Budget at a Glance — Page 3."
        )
        mock_completion = MagicMock()
        mock_completion.choices = [mock_choice]

        mock_groq_instance = MagicMock()
        mock_groq_instance.chat.completions.create.return_value = mock_completion

        with patch("groq.Groq", return_value=mock_groq_instance):
            response = self.client.post(
                "/chat",
                json={"question": "What is effective capital expenditure?", "top_k": 3},
            )
            self.assertEqual(response.status_code, 200)
            data = response.json()

            # Verify response schema fields
            self.assertEqual(data.get("mode"), "rag")
            self.assertIn("answer", data)
            self.assertIn("sources", data)
            self.assertGreaterEqual(len(data["sources"]), 1)

            # Verify chunk ID was scrubbed from answer text
            answer_text = data["answer"]
            self.assertNotIn("bs-2026-27-c0001", answer_text)
            self.assertNotIn("Source:", answer_text)

    @patch("services.chat_service.get_groq_config")
    def test_chat_handles_rate_limit_gracefully(self, mock_groq_config):
        from groq import RateLimitError
        mock_groq_config.return_value = ("fake_key_12345", "qwen/qwen3.8-27b")

        mock_groq_instance = MagicMock()
        mock_groq_instance.chat.completions.create.side_effect = RateLimitError(
            message="Rate limit reached",
            response=MagicMock(status_code=429),
            body=None,
        )

        with patch("groq.Groq", return_value=mock_groq_instance):
            response = self.client.post(
                "/chat",
                json={"question": "What is the deficit?", "top_k": 2},
            )
            self.assertEqual(response.status_code, 429)
            self.assertIn("temporarily rate-limited", response.json().get("detail", "").lower())
            self.assertIn("Retry-After", response.headers)

    # 6. Additional Pre-Deployment Rigorous Tests
    def test_get_document_pdf_valid_downloaded(self):
        response = self.client.get("/documents/key-2026-27/pdf")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.headers.get("content-type"), "application/pdf")
        self.assertIn("inline", response.headers.get("content-disposition", ""))
        self.assertIn("Key_to_Budget_Document_2026.pdf", response.headers.get("content-disposition", ""))

    def test_get_document_pdf_not_found(self):
        response = self.client.get("/documents/nonexistent-pdf-doc-xyz/pdf")
        self.assertEqual(response.status_code, 404)
        self.assertIn("not present on the server", response.json().get("detail", "").lower())

    def test_get_document_pdf_traversal_backslash(self):
        response = self.client.get("/documents/..%5C..%5Cmain.py/pdf")
        self.assertIn(response.status_code, (400, 404))

    def test_health_returns_phase6_and_vector_stats(self):
        # Explicit statistics request validates storage; health never triggers native loading.
        stats = self.client.get("/vector-store/stats")
        self.assertEqual(stats.status_code, 200)
        response = self.client.get("/health")
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data.get("status"), "healthy")
        self.assertEqual(data.get("phase"), 6)
        self.assertEqual(data.get("vector_store_status"), "ready")
        self.assertGreaterEqual(data.get("total_records", 0), 2600)
        self.assertGreaterEqual(data.get("documents_indexed", 0), 15)

    def test_chunks_summary_endpoint(self):
        response = self.client.get("/chunks/summary")
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertIn("total_chunks_created", data)
        self.assertIn("total_chunked_documents", data)
        self.assertGreater(data.get("total_chunks_created", 0), 0)

    def test_vector_search_with_year_filter(self):
        response = self.client.post(
            "/vector-store/search",
            json={"question": "capital expenditure", "financial_year": "2026-27", "top_k": 3},
        )
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data.get("financial_year_filter"), "2026-27")
        for r in data.get("results", []):
            self.assertEqual(r.get("financial_year"), "2026-27")

    @patch("services.chat_service.get_groq_config")
    def test_chat_with_message_field_instead_of_question(self, mock_groq_config):
        mock_groq_config.return_value = ("fake_key_12345", "qwen/qwen3.8-27b")
        mock_choice = MagicMock()
        mock_choice.message.content = "The budget outlines annual receipts and expenditures."
        mock_completion = MagicMock()
        mock_completion.choices = [mock_choice]
        mock_groq_instance = MagicMock()
        mock_groq_instance.chat.completions.create.return_value = mock_completion

        with patch("groq.Groq", return_value=mock_groq_instance):
            response = self.client.post(
                "/chat",
                json={"message": "What is the annual financial statement?", "top_k": 2},
            )
            self.assertEqual(response.status_code, 200)
            data = response.json()
            self.assertIn("budget outlines annual receipts", data.get("answer", ""))

    @patch("services.chat_service.get_groq_config")
    def test_chat_handles_authentication_error(self, mock_groq_config):
        from groq import AuthenticationError
        mock_groq_config.return_value = ("fake_invalid_key", "qwen/qwen3.8-27b")
        mock_groq_instance = MagicMock()
        mock_groq_instance.chat.completions.create.side_effect = AuthenticationError(
            message="Invalid API Key",
            response=MagicMock(status_code=401),
            body=None,
        )

        with patch("groq.Groq", return_value=mock_groq_instance):
            response = self.client.post(
                "/chat",
                json={"question": "What is the budget?", "top_k": 2},
            )
            self.assertEqual(response.status_code, 503)
            self.assertIn("authentication failed", response.json().get("detail", "").lower())

    @patch("services.chat_service.get_groq_config")
    def test_chat_handles_invalid_model_error(self, mock_groq_config):
        from groq import APIStatusError
        mock_groq_config.return_value = ("fake_key", "non-existent-model")
        mock_groq_instance = MagicMock()
        mock_groq_instance.chat.completions.create.side_effect = APIStatusError(
            message="Model not found (404)",
            response=MagicMock(status_code=404),
            body=None,
        )

        with patch("groq.Groq", return_value=mock_groq_instance):
            response = self.client.post(
                "/chat",
                json={"question": "What is the budget?", "top_k": 2},
            )
            self.assertEqual(response.status_code, 503)
            self.assertIn("rejected model", response.json().get("detail", "").lower())

    def test_chat_missing_credentials_raises_503(self):
        with patch.dict(os.environ, {"GROQ_API_KEY": ""}):
            with patch("services.chat_service.ENV_FILE", Path("/nonexistent/.env")):
                response = self.client.post(
                    "/chat",
                    json={"question": "What is the budget?", "top_k": 2},
                )
                self.assertEqual(response.status_code, 503)
                self.assertIn("api key is not configured", response.json().get("detail", "").lower())


if __name__ == "__main__":
    unittest.main()
