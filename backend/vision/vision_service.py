"""Multimodal Vision Service for BudgetIQ.

Provides:
- Deep structured extraction of tables, numerical allocations, and charts using Qwen2.5-VL (qwen/qwen3.8-27b on Groq).
- Multi-turn conversational question answering with persistent image grounding and dialogue memory.
- Optional hybrid grounding: blends visible image tables with official Union Budget PDF context where queries reference both.
"""

import os
import re
import threading
import time
import logging
from typing import Dict, Any, List, Optional
from dotenv import load_dotenv
from pathlib import Path
from runtime_resources import serialized_model_work
from perf_timing import record_stage, log_stage_event, elapsed_ms
from groq_transport import complete, complete_with_schedule, stream_complete_with_schedule, GroqUnavailable
from services.llm_router import (
    complete_with_provider_fallback,
    stream_with_provider_fallback,
    AllProvidersUnavailable,
    NonRecoverableProviderError,
)

from vision.config import VisionConfig

logger = logging.getLogger("budgetiq.vision.service")


VISION_SYSTEM_INSTRUCTION = (
    "You are BudgetIQ Vision, an Indian Union Budget financial analysis and document vision assistant.\n"
    "You answer questions based on the provided financial document image, structured table extraction, "
    "and prior dialogue history.\n"
    "Strict Guidelines:\n"
    "1. Ground all factual and financial claims strictly on the visible content of the image.\n"
    "2. Transcribe and verify all numbers, allocations, figures, and percentages exactly as shown. Do not invent or extrapolate unlisted numbers.\n"
    "3. If a specific figure, category, or detail is not visible or legible in the image, explicitly state that it cannot be determined from the image.\n"
    "4. When comparing categories or calculating percentages/growth, clearly show your arithmetic step-by-step.\n"
    "5. Accurately preserve units (e.g. ₹ Crore, Lakhs, percentage %, FY 2026-27).\n"
    "6. If official Union Budget document citations are also provided, clearly distinguish facts visible in the uploaded image from facts cited from official government PDFs.\n"
    "7. Do NOT output a 'Source:' or 'Sources:' citation line or raw internal chunk IDs."
)

EXTRACTION_SYSTEM_INSTRUCTION = (
    "You are a precision document extraction engine specialized in Indian Union Budget documents, financial tables, charts, and infographics.\n"
    "Extract all information visible in this image into a comprehensive, highly organized markdown summary:\n"
    "1. Document Title & Header: Identify the document name, ministry, department, and financial year.\n"
    "2. Tabular Data: Transcribe any visible tables into exact markdown tables with correct row and column headers.\n"
    "3. Financial Numbers & Units: Extract every numerical allocation, estimate (BE/RE/Actuals), and unit (₹ Crore, Lakh, etc.).\n"
    "4. Charts & Trends: Describe any bar charts, pie charts, legends, percentages, or growth trends.\n"
    "5. Footnotes & Notes: Transcribe small print, explanatory notes, and asterisks.\n"
    "Do not summarize away numbers. Retain all granular data."
)


_VISION_CLIENT_LOCK = threading.Lock()
_cached_vision_client = None
_cached_vision_cls = None
_cached_vision_key = None


def get_groq_vision_client():
    """Create and reuse a configured Groq HTTP keep-alive client."""
    global _cached_vision_client, _cached_vision_cls, _cached_vision_key
    from groq import Groq
    api_key = os.getenv("GROQ_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("GROQ_API_KEY is not configured in backend/.env")
    with _VISION_CLIENT_LOCK:
        if (
            _cached_vision_client is not None
            and _cached_vision_cls is Groq
            and _cached_vision_key == api_key
        ):
            return _cached_vision_client
        client = Groq(api_key=api_key, timeout=6.0, max_retries=0)
        if getattr(Groq, "__module__", "").startswith("groq"):
            _cached_vision_client = client
            _cached_vision_cls = Groq
            _cached_vision_key = api_key
        return client


class VisionService:
    """Singleton service for multimodal image analysis and conversational answering."""

    _instance: Optional["VisionService"] = None

    @classmethod
    def get_instance(cls) -> "VisionService":
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def extract_structured_analysis(self, image_data_url: str) -> str:
        """Call vision-capable provider chain (Groq -> Gemini -> OpenRouter) for structured extraction."""
        model_name = VisionConfig.GROQ_VISION_MODEL
        messages = [
            {"role": "system", "content": EXTRACTION_SYSTEM_INSTRUCTION},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Please provide an exhaustive extraction of all text, tables, and numerical allocations in this image."},
                    {"type": "image_url", "image_url": {"url": image_data_url}},
                ],
            },
        ]
        try:
            logger.info(f"Extracting structured table/chart data with vision model '{model_name}'...")
            log_stage_event("vision_extraction_groq_start", f"model={model_name}")
            t_vis_ext = time.perf_counter()
            res = complete_with_provider_fallback(
                messages=messages,
                temperature=0.1,
                max_tokens=1024,
                requires_vision=True,
                groq_client_factory=lambda _: get_groq_vision_client(),
            )
            record_stage("vision_extraction_groq", elapsed_ms(t_vis_ext))
            return (res.get("text") or "").strip() or "No structured data could be extracted from this image."
        except (GroqUnavailable, AllProvidersUnavailable):
            raise
        except NonRecoverableProviderError as nrpe:
            raise RuntimeError(str(nrpe)) from nrpe
        except Exception as e:
            logger.error(f"Structured vision extraction failed: {e}")
            raise RuntimeError(f"Vision model extraction failed: {str(e)}") from e

    def _build_multiturn_messages(
        self,
        question: str,
        image_context: Dict[str, Any],
        dialogue_turns: Optional[List[Dict[str, Any]]] = None,
        rag_sources: Optional[List[Dict[str, Any]]] = None,
    ) -> List[Dict[str, Any]]:
        """Build multi-turn vision prompt messages and load only the selected image from disk."""
        turns = dialogue_turns or []
        messages: List[Dict[str, Any]] = [
            {"role": "system", "content": VISION_SYSTEM_INSTRUCTION}
        ]
        for turn in turns[-6:]:
            messages.append({"role": "user", "content": turn["question"]})
            messages.append({"role": "assistant", "content": turn["answer"]})

        prompt_parts = [
            f"User Question: {question}\n",
            f"--- Structured Table/Data Extraction from Uploaded Image ---\n{image_context.get('structured_analysis', '')}\n",
        ]
        if rag_sources:
            doc_context_blocks = []
            for idx, s in enumerate(rag_sources[:4], 1):
                doc_title = s.get("doc", "Budget Document")
                page = s.get("page", "")
                text = s.get("text", s.get("excerpt", ""))
                doc_context_blocks.append(f"[{idx}] {doc_title} ({page}): {text}")
            prompt_parts.append(
                "--- Related Official Union Budget PDF Excerpts ---\n"
                + "\n\n".join(doc_context_blocks)
                + "\n(Use this only if the user query asks to compare with official budget records.)\n"
            )
        prompt_text = "\n".join(prompt_parts)

        t_img_load = time.perf_counter()
        from vision.image_processor import format_data_url
        data_url = image_context.get("data_url")
        if not data_url:
            image_path = Path(image_context["file_path"])
            if not image_path.is_file():
                raise RuntimeError("The uploaded image is no longer on this server. Please upload it again.")
            if image_path.stat().st_size > VisionConfig.MAX_IMAGE_SIZE_BYTES:
                raise RuntimeError("Stored image exceeds the configured upload size limit.")
            data_url = format_data_url(image_path.read_bytes(), image_context["mime_type"])
        record_stage("vision_image_load_base64", elapsed_ms(t_img_load))

        messages.append({
            "role": "user",
            "content": [
                {"type": "text", "text": prompt_text},
                {"type": "image_url", "image_url": {"url": data_url}},
            ],
        })
        return messages

    @staticmethod
    def clean_vision_answer(raw_answer: str) -> str:
        cleaned = re.sub(r'\(?\b[Cc]hunk\s*ID:\s*[a-zA-Z0-9_\-]+\)?', '', raw_answer)
        cleaned = re.sub(r'\b(?:bs|bag|key|rec|fb|afs)-\d{4}-\d{2}-c\d{4}\b', '', cleaned, flags=re.IGNORECASE)
        return cleaned.strip() or "I was unable to answer based on the provided image."

    def answer_multiturn_query(
        self,
        question: str,
        image_context: Dict[str, Any],
        dialogue_turns: Optional[List[Dict[str, Any]]] = None,
        rag_sources: Optional[List[Dict[str, Any]]] = None,
    ) -> str:
        """Answer a question in an ongoing image conversation using image + history + prompt."""
        model_name = VisionConfig.GROQ_VISION_MODEL
        messages = self._build_multiturn_messages(question, image_context, dialogue_turns, rag_sources)

        try:
            logger.info(f"Generating vision answer using '{model_name}'")
            log_stage_event("vision_groq_start", f"model={model_name}")
            t_vis_gen = time.perf_counter()
            res = complete_with_provider_fallback(
                messages=messages,
                temperature=0.2,
                max_tokens=800,
                requires_vision=True,
                groq_client_factory=lambda _: get_groq_vision_client(),
            )
            record_stage("vision_groq_generation", elapsed_ms(t_vis_gen))
            return self.clean_vision_answer(res.get("text") or "")
        except (GroqUnavailable, AllProvidersUnavailable):
            raise
        except NonRecoverableProviderError as nrpe:
            raise RuntimeError(str(nrpe)) from nrpe
        except Exception as e:
            logger.error(f"Vision answer generation failed: {e}")
            raise RuntimeError(f"Failed to generate vision answer: {str(e)}") from e

    def stream_multiturn_query(
        self,
        question: str,
        image_context: Dict[str, Any],
        dialogue_turns: Optional[List[Dict[str, Any]]] = None,
        rag_sources: Optional[List[Dict[str, Any]]] = None,
        status_cb=None,
        cancel_event=None,
        wait_budget_s: Optional[float] = None,
    ):
        """Stream vision answer tokens progressively across vision-capable providers."""
        model_name = VisionConfig.GROQ_VISION_MODEL
        messages = self._build_multiturn_messages(question, image_context, dialogue_turns, rag_sources)

        logger.info(f"Streaming vision answer using '{model_name}'")
        log_stage_event("vision_groq_start", f"model={model_name} stream=true")
        t_vis_gen = time.perf_counter()
        try:
            for ev, payload in stream_with_provider_fallback(
                messages=messages,
                temperature=0.2,
                max_tokens=800,
                requires_vision=True,
                groq_client_factory=lambda _: get_groq_vision_client(),
                status_cb=status_cb,
                cancel_event=cancel_event,
                wait_budget_s=wait_budget_s,
            ):
                if ev == "token" and payload.get("token"):
                    yield payload["token"]
            record_stage("vision_groq_generation", elapsed_ms(t_vis_gen))
        except (GroqUnavailable, AllProvidersUnavailable):
            raise
        except NonRecoverableProviderError as nrpe:
            raise RuntimeError(str(nrpe)) from nrpe
        except Exception as e:
            logger.error(f"Vision streaming answer failed: {e}")
            raise RuntimeError(f"Failed to generate vision answer: {str(e)}") from e
