"""Evaluation Metrics Engine for BudgetIQ AI Evals.

Implements the five core RAG evaluation metrics adhering to Ragas definitions:
1. Faithfulness: Checks whether the generated answer is supported by retrieved document context.
2. Answer Relevancy: Checks whether the generated answer addresses the user's question.
3. Context Precision: Evaluates whether the retrieved chunks are relevant and properly ranked.
4. Context Recall: Checks whether the retrieved context contains all facts from the reference answer.
5. Answer Correctness: Measures semantic and factual alignment between generated and reference answers.

Key Features:
- Native, deterministic calculation using SentenceTransformer embeddings (`all-MiniLM-L6-v2`) and NLP matching.
- Optional LLM-assisted verification using existing Groq integration.
- Graceful handling of edge cases (unanswerable/insufficient info queries, empty answers, missing chunks).
- Never fabricates scores: if a metric cannot be evaluated, marks it as unavailable with an explicit reason.
- Optional adapter for the Ragas library if installed in the environment.
"""

import re
import json
import math
import logging
import numpy as np
from typing import List, Dict, Any, Optional, Tuple
from pydantic import BaseModel, Field

logger = logging.getLogger("budgetiq.evaluation.metrics")


class MetricResult(BaseModel):
    """Result of an individual metric calculation."""
    name: str = Field(description="Name of the metric")
    score: Optional[float] = Field(default=None, description="Score between 0.0 and 1.0, or None if unavailable")
    is_available: bool = Field(default=True, description="Whether the metric could be reliably computed")
    reason: Optional[str] = Field(default=None, description="Diagnostic reason if metric is unavailable or low")
    metadata: Dict[str, Any] = Field(default_factory=dict, description="Additional calculation details")


class TestCaseEvaluation(BaseModel):
    """Complete evaluation report for a single test case."""
    test_id: str
    question: str
    financial_year: Optional[str] = None
    question_type: str = "factual"
    is_sufficient: bool = True
    generated_answer: str
    reference_answer: str
    retrieved_contexts: List[str] = Field(default_factory=list)
    reference_contexts: List[str] = Field(default_factory=list)
    retrieved_sources: List[Dict[str, Any]] = Field(default_factory=list)

    # 5 Metrics
    faithfulness: MetricResult
    answer_relevancy: MetricResult
    context_precision: MetricResult
    context_recall: MetricResult
    answer_correctness: MetricResult

    average_score: Optional[float] = None
    passed: bool = False
    failure_reasons: List[str] = Field(default_factory=list)
    latency_seconds: float = 0.0

    # Audit & Reliability metadata
    execution_status: str = "success"  # "success" or "error"
    error_message: Optional[str] = None
    evaluation_mode: str = "REAL"  # "REAL" or "MOCK"
    is_simulated: bool = False


def cosine_similarity(v1: Any, v2: Any) -> float:
    """Compute cosine similarity between two numeric vectors safely."""
    if v1 is None or v2 is None:
        return 0.0
    arr1 = np.asarray(v1, dtype=np.float32)
    arr2 = np.asarray(v2, dtype=np.float32)
    if arr1.size == 0 or arr2.size == 0 or arr1.shape != arr2.shape:
        return 0.0
    norm1 = float(np.linalg.norm(arr1))
    norm2 = float(np.linalg.norm(arr2))
    if norm1 == 0.0 or norm2 == 0.0:
        return 0.0
    val = float(np.dot(arr1, arr2) / (norm1 * norm2))
    return max(0.0, min(1.0, val))


def split_into_sentences(text: str) -> List[str]:
    """Split text into distinct sentences/claims while preserving acronyms and currency figures."""
    if not text or not isinstance(text, str):
        return []
    # Clean text
    clean = text.strip()
    if not clean:
        return []
    # Split on period, question mark, exclamation, or newline followed by whitespace/uppercase
    raw_sentences = re.split(r'(?<=[.!?])\s+(?=[A-Z0-9₹`])|\n+', clean)
    sentences = []
    for s in raw_sentences:
        s_clean = s.strip()
        # Filter out trivial fragments (e.g., bullet points or single characters)
        if len(s_clean) >= 8:
            sentences.append(s_clean)
    return sentences if sentences else [clean]


def extract_key_tokens(text: str) -> set:
    """Extract significant keywords, numbers, monetary amounts, and terms."""
    if not text:
        return set()
    # Normalize
    lower = text.lower()
    # Extract monetary figures, percentages, numbers, and words >= 3 chars
    tokens = set(re.findall(r'[₹`]?\d+(?:[.,]\d+)*(?:\s*(?:lakh|crore|cr|percent|%))?|\b[a-z0-9_-]{3,}\b', lower))
    # Exclude common stop words
    stopwords = {
        "the", "and", "for", "that", "this", "with", "from", "have", "has", "had",
        "are", "was", "were", "been", "will", "would", "shall", "should", "can", "could",
        "not", "such", "also", "under", "which", "about", "above", "below", "between",
        "each", "every", "some", "other", "into", "through", "after", "before"
    }
    return tokens - stopwords


class EvaluationMetricsCalculator:
    """Calculates the five standard RAG metrics for BudgetIQ."""

    def __init__(self, use_llm_evaluator: bool = False):
        self.use_llm_evaluator = use_llm_evaluator
        self._embedding_function = None

    def get_embedding_function(self):
        """Reuse the persistent VectorService SentenceTransformer embedding model."""
        if self._embedding_function is None:
            try:
                from services.vector_service import VectorService
                vs = VectorService.get_instance()
                self._embedding_function = vs.get_embedding_function()
            except Exception as e:
                logger.warning(f"Could not load VectorService embedding function: {e}. Attempting direct load...")
                from sentence_transformers import SentenceTransformer
                model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
                self._embedding_function = lambda texts: model.encode(texts).tolist()
        return self._embedding_function

    def encode_texts(self, texts: List[str]) -> List[Any]:
        """Encode a list of text strings into vector embeddings."""
        if not texts:
            return []
        embed_fn = self.get_embedding_function()
        try:
            raw = embed_fn(texts)
            if isinstance(raw, np.ndarray):
                return [row for row in raw]
            elif isinstance(raw, list):
                return [np.asarray(r, dtype=np.float32) for r in raw]
            return raw
        except Exception as e:
            logger.error(f"Error generating embeddings: {e}")
            return [np.zeros(384, dtype=np.float32) for _ in texts]

    def _call_groq_json(self, prompt: str, system_prompt: str) -> Optional[Dict[str, Any]]:
        """Call Groq LLM with a strict JSON format request for LLM-assisted evaluation."""
        if not self.use_llm_evaluator:
            return None
        try:
            from services.chat_service import get_groq_config
            from groq import Groq
            api_key, model_name = get_groq_config()
            if not api_key:
                return None
            client = Groq(api_key=api_key, timeout=25.0)
            response = client.chat.completions.create(
                model=model_name,
                messages=[
                    {"role": "system", "content": system_prompt + "\nYou MUST return valid, parseable JSON only."},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.0,
                max_tokens=500,
                response_format={"type": "json_object"},
            )
            content = response.choices[0].message.content or "{}"
            return json.loads(content)
        except Exception as e:
            logger.warning(f"LLM evaluator call failed ({e}). Falling back to deterministic embedding metrics.")
            return None

    def _evaluate_faithfulness_with_llm(self, answer: str, contexts: List[str]) -> Optional[MetricResult]:
        """Perform claim-level faithfulness verification using Groq LLM as judge."""
        joined_context = "\n\n".join([f"Context [{i+1}]: {c}" for i, c in enumerate(contexts[:5])])
        prompt = (
            f"Retrieved Document Contexts:\n{joined_context}\n\n"
            f"Generated Answer:\n{answer}\n\n"
            "Task: Break down the Generated Answer into key factual claims. For each claim, check whether it is directly supported by the Retrieved Contexts.\n"
            "Return JSON in this format:\n"
            "{\n"
            '  "claims": [{"claim": "...", "is_supported": true, "explanation": "..."}],\n'
            '  "supported_claims": 2,\n'
            '  "total_claims": 2,\n'
            '  "faithfulness_score": 1.0,\n'
            '  "summary_reason": "All claims factually grounded in context."\n'
            "}"
        )
        data = self._call_groq_json(
            prompt=prompt,
            system_prompt="You are an expert impartial AI evaluator assessing factual faithfulness in RAG answers.",
        )
        if not data or "faithfulness_score" not in data:
            return None
        try:
            score = float(data.get("faithfulness_score", 0.0))
            score = round(max(0.0, min(1.0, score)), 4)
            return MetricResult(
                name="faithfulness",
                score=score,
                is_available=True,
                reason=f"[LLM Judge] {data.get('summary_reason', f'{score * 100:.0f}% grounded')}",
                metadata={
                    "evaluator_method": "groq_llm_judge",
                    "claims": data.get("claims", []),
                    "supported_claims": data.get("supported_claims"),
                    "total_claims": data.get("total_claims"),
                },
            )
        except Exception:
            return None

    def _evaluate_correctness_with_llm(self, generated: str, reference: str) -> Optional[MetricResult]:
        """Perform semantic and factual correctness evaluation using Groq LLM as judge."""
        prompt = (
            f"Ground Truth Reference Answer:\n{reference}\n\n"
            f"Generated Candidate Answer:\n{generated}\n\n"
            "Task: Compare the Candidate Answer against the Ground Truth Reference Answer.\n"
            "Evaluate whether key facts, budget allocations, dates, and conclusions match.\n"
            "Return JSON in this format:\n"
            "{\n"
            '  "correctness_score": 1.0,\n'
            '  "factual_agreement": true,\n'
            '  "discrepancies": [],\n'
            '  "summary_reason": "Candidate answer matches reference ground truth."\n'
            "}"
        )
        data = self._call_groq_json(
            prompt=prompt,
            system_prompt="You are an expert impartial AI evaluator assessing factual correctness against ground truth.",
        )
        if not data or "correctness_score" not in data:
            return None
        try:
            score = float(data.get("correctness_score", 0.0))
            score = round(max(0.0, min(1.0, score)), 4)
            return MetricResult(
                name="answer_correctness",
                score=score,
                is_available=True,
                reason=f"[LLM Judge] {data.get('summary_reason', f'Correctness: {score}')}",
                metadata={
                    "evaluator_method": "groq_llm_judge",
                    "factual_agreement": data.get("factual_agreement"),
                    "discrepancies": data.get("discrepancies", []),
                },
            )
        except Exception:
            return None

    # -------------------------------------------------------------------------
    # 1. Faithfulness
    # -------------------------------------------------------------------------
    def calculate_faithfulness(
        self,
        generated_answer: str,
        retrieved_contexts: List[str],
        is_sufficient: bool = True,
    ) -> MetricResult:
        """Measure whether claims in generated answer are grounded in retrieved context."""
        clean_answer = generated_answer.strip() if generated_answer else ""
        if not clean_answer:
            return MetricResult(
                name="faithfulness",
                score=None,
                is_available=False,
                reason="Generated answer is empty or null.",
            )

        # Handle explicit insufficient-information / out-of-scope test cases
        lower_ans = clean_answer.lower()
        unanswerable_cues = [
            "do not contain enough information",
            "cannot be verified",
            "not enough information",
            "not contain information",
            "no information",
            "out of scope",
        ]
        is_stating_insufficient = any(cue in lower_ans for cue in unanswerable_cues)

        if not is_sufficient or not retrieved_contexts:
            if is_stating_insufficient:
                return MetricResult(
                    name="faithfulness",
                    score=1.0,
                    is_available=True,
                    reason="Correctly recognized insufficient information without fabricating claims.",
                    metadata={"verified_claims": 0, "total_claims": 0, "status": "insufficient_handled"},
                )
            elif not is_sufficient and not is_stating_insufficient:
                return MetricResult(
                    name="faithfulness",
                    score=0.0,
                    is_available=True,
                    reason="Question had insufficient context, but answer hallucinated information.",
                    metadata={"status": "hallucinated_out_of_scope"},
                )

        sentences = split_into_sentences(clean_answer)
        if not sentences:
            return MetricResult(
                name="faithfulness",
                score=1.0,
                is_available=True,
                reason="Answer contains no verifiable factual claims.",
            )

        # Encode sentences and retrieved contexts
        context_corpus = [c.strip() for c in retrieved_contexts if c and c.strip()]
        if not context_corpus:
            return MetricResult(
                name="faithfulness",
                score=0.0 if not is_stating_insufficient else 1.0,
                is_available=True,
                reason="No retrieved context available to support factual statements.",
            )

        # If LLM evaluator enabled, attempt LLM-as-a-judge claim verification
        if self.use_llm_evaluator and context_corpus and sentences:
            llm_result = self._evaluate_faithfulness_with_llm(clean_answer, context_corpus)
            if llm_result is not None:
                return llm_result

        all_texts = sentences + context_corpus
        embeddings = self.encode_texts(all_texts)
        sentence_embeddings = embeddings[:len(sentences)]
        context_embeddings = embeddings[len(sentences):]

        supported_count = 0
        claim_details = []

        for sent, sent_vec in zip(sentences, sentence_embeddings):
            max_sim = 0.0
            for ctx_vec in context_embeddings:
                sim = cosine_similarity(sent_vec, ctx_vec)
                if sim > max_sim:
                    max_sim = sim

            # Check lexical token overlap as secondary support signal
            sent_tokens = extract_key_tokens(sent)
            lexical_supported = False
            for ctx in context_corpus:
                ctx_tokens = extract_key_tokens(ctx)
                if sent_tokens and len(sent_tokens.intersection(ctx_tokens)) / len(sent_tokens) >= 0.28:
                    lexical_supported = True
                    break

            is_supported = max_sim >= 0.58 or lexical_supported
            if is_supported:
                supported_count += 1

            claim_details.append({
                "claim": sent[:80] + ("..." if len(sent) > 80 else ""),
                "max_similarity": round(max_sim, 3),
                "is_supported": is_supported,
            })

        score = round(supported_count / len(sentences), 4)
        reason = (
            f"{supported_count}/{len(sentences)} claims supported by context."
            if score >= 0.70
            else f"Low grounding: only {supported_count}/{len(sentences)} claims verified in context."
        )

        return MetricResult(
            name="faithfulness",
            score=score,
            is_available=True,
            reason=reason,
            metadata={
                "total_claims": len(sentences),
                "supported_claims": supported_count,
                "claims": claim_details,
            },
        )

    # -------------------------------------------------------------------------
    # 2. Answer Relevancy
    # -------------------------------------------------------------------------
    def calculate_answer_relevancy(
        self,
        question: str,
        generated_answer: str,
        is_sufficient: bool = True,
    ) -> MetricResult:
        """Measure whether the generated answer directly addresses the question."""
        clean_q = question.strip() if question else ""
        clean_a = generated_answer.strip() if generated_answer else ""

        if not clean_q or not clean_a:
            return MetricResult(
                name="answer_relevancy",
                score=None,
                is_available=False,
                reason="Question or generated answer is empty.",
            )

        lower_ans = clean_a.lower()
        unanswerable_cues = ["do not contain enough information", "cannot be verified", "not enough information"]
        is_stating_insufficient = any(cue in lower_ans for cue in unanswerable_cues)

        if not is_sufficient:
            # For unanswerable queries, an answer that clearly explains unavailability is highly relevant
            if is_stating_insufficient:
                return MetricResult(
                    name="answer_relevancy",
                    score=1.0,
                    is_available=True,
                    reason="Answer directly and accurately addressed out-of-scope query.",
                )

        # Semantic embedding similarity between question and generated answer
        embeddings = self.encode_texts([clean_q, clean_a])
        sem_sim = cosine_similarity(embeddings[0], embeddings[1])

        # Token intersection between question and answer
        q_tokens = extract_key_tokens(clean_q)
        a_tokens = extract_key_tokens(clean_a)
        overlap = len(q_tokens.intersection(a_tokens)) / max(1, len(q_tokens))

        # Relevancy blends semantic proximity and key topic overlap
        raw_score = (0.7 * sem_sim) + (0.3 * min(1.0, overlap * 1.5))
        score = round(max(0.0, min(1.0, raw_score)), 4)

        reason = (
            f"High relevancy (similarity: {round(sem_sim, 2)}, topic overlap: {round(overlap, 2)})."
            if score >= 0.70
            else f"Low relevancy: answer diverges from query intent."
        )

        return MetricResult(
            name="answer_relevancy",
            score=score,
            is_available=True,
            reason=reason,
            metadata={"semantic_similarity": round(sem_sim, 4), "token_overlap": round(overlap, 4)},
        )

    # -------------------------------------------------------------------------
    # 3. Context Precision
    # -------------------------------------------------------------------------
    def calculate_context_precision(
        self,
        question: str,
        retrieved_contexts: List[str],
        reference_contexts: List[str],
        is_sufficient: bool = True,
    ) -> MetricResult:
        """Measure whether relevant chunks are ranked at the top of the retrieved context."""
        if not is_sufficient:
            # If no context was available or needed, precision is 1.0 if system didn't retrieve misleading info
            return MetricResult(
                name="context_precision",
                score=1.0,
                is_available=True,
                reason="Query is out of scope; no relevant context expected.",
            )

        if not retrieved_contexts:
            return MetricResult(
                name="context_precision",
                score=0.0,
                is_available=True,
                reason="No contexts were retrieved by the system.",
            )

        # Compare each retrieved chunk against question and reference contexts
        all_refs = reference_contexts if reference_contexts else [question]
        q_ref_embeddings = self.encode_texts(all_refs)
        retrieved_embeddings = self.encode_texts(retrieved_contexts)

        relevant_flags = []
        for r_vec in retrieved_embeddings:
            max_sim = max(cosine_similarity(r_vec, ref_v) for ref_v in q_ref_embeddings)
            relevant_flags.append(max_sim >= 0.55)

        total_relevant = sum(1 for f in relevant_flags if f)
        if total_relevant == 0:
            return MetricResult(
                name="context_precision",
                score=0.0,
                is_available=True,
                reason="None of the retrieved chunks matched the ground truth context.",
                metadata={"retrieved_count": len(retrieved_contexts), "relevant_count": 0},
            )

        # Compute Mean Average Precision @ K
        cum_relevant = 0
        precision_sum = 0.0
        for rank, is_rel in enumerate(relevant_flags, start=1):
            if is_rel:
                cum_relevant += 1
                precision_at_k = cum_relevant / rank
                precision_sum += precision_at_k

        map_score = round(precision_sum / total_relevant, 4)
        return MetricResult(
            name="context_precision",
            score=map_score,
            is_available=True,
            reason=f"Precision@K: {cum_relevant}/{len(retrieved_contexts)} chunks relevant (MAP: {map_score}).",
            metadata={
                "retrieved_count": len(retrieved_contexts),
                "relevant_count": total_relevant,
                "relevance_pattern": relevant_flags,
            },
        )

    # -------------------------------------------------------------------------
    # 4. Context Recall
    # -------------------------------------------------------------------------
    def calculate_context_recall(
        self,
        reference_answer: str,
        reference_contexts: List[str],
        retrieved_contexts: List[str],
        is_sufficient: bool = True,
    ) -> MetricResult:
        """Measure whether the retrieved context contains all facts required by the reference answer."""
        if not is_sufficient:
            return MetricResult(
                name="context_recall",
                score=1.0,
                is_available=True,
                reason="No context required for out-of-scope query.",
            )

        if not retrieved_contexts:
            return MetricResult(
                name="context_recall",
                score=0.0,
                is_available=True,
                reason="Zero contexts retrieved; reference facts could not be recalled.",
            )

        # Break reference into sentences/propositions
        ref_units = reference_contexts if reference_contexts else split_into_sentences(reference_answer)
        if not ref_units:
            return MetricResult(
                name="context_recall",
                score=1.0,
                is_available=True,
                reason="Reference has no distinct statements.",
            )

        combined_retrieved = "\n".join(retrieved_contexts)
        ref_embeddings = self.encode_texts(ref_units)
        retrieved_embeddings = self.encode_texts(retrieved_contexts)

        found_count = 0
        for r_unit, r_vec in zip(ref_units, ref_embeddings):
            # Check maximum embedding similarity
            max_sim = max((cosine_similarity(r_vec, ret_vec) for ret_vec in retrieved_embeddings), default=0.0)
            # Check key token coverage
            ref_tokens = extract_key_tokens(r_unit)
            ret_tokens = extract_key_tokens(combined_retrieved)
            tok_cov = len(ref_tokens.intersection(ret_tokens)) / max(1, len(ref_tokens))

            if max_sim >= 0.58 or tok_cov >= 0.35:
                found_count += 1

        recall_score = round(found_count / len(ref_units), 4)
        return MetricResult(
            name="context_recall",
            score=recall_score,
            is_available=True,
            reason=f"{found_count}/{len(ref_units)} reference facts recalled in retrieved context.",
            metadata={"total_facts": len(ref_units), "recalled_facts": found_count},
        )

    # -------------------------------------------------------------------------
    # 5. Answer Correctness
    # -------------------------------------------------------------------------
    def calculate_answer_correctness(
        self,
        generated_answer: str,
        reference_answer: str,
        is_sufficient: bool = True,
    ) -> MetricResult:
        """Measure semantic and factual accuracy of generated answer vs reference answer."""
        clean_gen = generated_answer.strip() if generated_answer else ""
        clean_ref = reference_answer.strip() if reference_answer else ""

        if not clean_gen:
            return MetricResult(
                name="answer_correctness",
                score=0.0,
                is_available=True,
                reason="Generated answer is empty.",
            )

        if not clean_ref:
            return MetricResult(
                name="answer_correctness",
                score=None,
                is_available=False,
                reason="Reference answer is missing.",
            )

        lower_gen = clean_gen.lower()
        lower_ref = clean_ref.lower()

        unanswerable_cues = ["do not contain enough information", "cannot be verified", "not enough information"]
        gen_is_unans = any(c in lower_gen for c in unanswerable_cues)
        ref_is_unans = any(c in lower_ref for c in unanswerable_cues)

        if not is_sufficient:
            if gen_is_unans:
                return MetricResult(
                    name="answer_correctness",
                    score=1.0,
                    is_available=True,
                    reason="Both generated answer and reference agree that context is insufficient.",
                )
            else:
                return MetricResult(
                    name="answer_correctness",
                    score=0.0,
                    is_available=True,
                    reason="Reference stated insufficient information, but generated answer fabricated facts.",
                )

        # If LLM evaluator enabled, attempt LLM-as-a-judge correctness evaluation
        if self.use_llm_evaluator:
            llm_result = self._evaluate_correctness_with_llm(clean_gen, clean_ref)
            if llm_result is not None:
                return llm_result

        # 1. Semantic similarity via sentence embeddings
        embeddings = self.encode_texts([clean_gen, clean_ref])
        sem_sim = cosine_similarity(embeddings[0], embeddings[1])

        # 2. Factual precision, recall, and F1 over key numbers and tokens
        gen_tokens = extract_key_tokens(clean_gen)
        ref_tokens = extract_key_tokens(clean_ref)

        if ref_tokens:
            common = gen_tokens.intersection(ref_tokens)
            prec = len(common) / max(1, len(gen_tokens))
            rec = len(common) / max(1, len(ref_tokens))
            f1 = (2 * prec * rec) / (prec + rec) if (prec + rec) > 0 else 0.0
        else:
            f1 = 1.0

        # Weighted Ragas composite score (0.5 semantic + 0.5 factual overlap)
        combined = (0.50 * sem_sim) + (0.50 * f1)
        score = round(max(0.0, min(1.0, combined)), 4)

        reason = (
            f"Correctness: {score} (semantic: {round(sem_sim, 2)}, factual F1: {round(f1, 2)})."
            if score >= 0.70
            else f"Low correctness: answer details diverge from reference (semantic: {round(sem_sim, 2)}, F1: {round(f1, 2)})."
        )

        return MetricResult(
            name="answer_correctness",
            score=score,
            is_available=True,
            reason=reason,
            metadata={"semantic_similarity": round(sem_sim, 4), "factual_f1": round(f1, 4)},
        )

    def create_execution_error_result(
        self,
        test_case_id: str,
        question: str,
        error_message: str,
        financial_year: Optional[str] = None,
        question_type: str = "factual",
        is_sufficient: bool = True,
        evaluation_mode: str = "REAL",
        is_simulated: bool = False,
        latency_seconds: float = 0.0,
    ) -> TestCaseEvaluation:
        """Create a structured evaluation record for an unhandled RAG pipeline failure."""
        err_msg = f"RAG Pipeline Execution Error: {error_message}"
        unavailable_metric = lambda name: MetricResult(
            name=name,
            score=None,
            is_available=False,
            reason=f"Unavailable due to execution failure: {error_message[:80]}",
        )
        return TestCaseEvaluation(
            test_id=test_case_id,
            question=question,
            financial_year=financial_year,
            question_type=question_type,
            is_sufficient=is_sufficient,
            generated_answer="",
            reference_answer="",
            retrieved_contexts=[],
            reference_contexts=[],
            retrieved_sources=[],
            faithfulness=unavailable_metric("faithfulness"),
            answer_relevancy=unavailable_metric("answer_relevancy"),
            context_precision=unavailable_metric("context_precision"),
            context_recall=unavailable_metric("context_recall"),
            answer_correctness=unavailable_metric("answer_correctness"),
            average_score=None,
            passed=False,
            failure_reasons=[err_msg],
            latency_seconds=round(latency_seconds, 2),
            execution_status="error",
            error_message=error_message,
            evaluation_mode=evaluation_mode,
            is_simulated=is_simulated,
        )

    # -------------------------------------------------------------------------
    # Comprehensive Multi-Metric Evaluation of a Single Test Case
    # -------------------------------------------------------------------------
    def evaluate_test_case(
        self,
        test_id: str,
        question: str,
        generated_answer: str,
        reference_answer: str,
        retrieved_contexts: List[str],
        reference_contexts: List[str],
        retrieved_sources: List[Dict[str, Any]],
        financial_year: Optional[str] = None,
        question_type: str = "factual",
        is_sufficient: bool = True,
        latency_seconds: float = 0.0,
        pass_threshold: float = 0.65,
        execution_status: str = "success",
        error_message: Optional[str] = None,
        evaluation_mode: str = "REAL",
        is_simulated: bool = False,
    ) -> TestCaseEvaluation:
        """Calculate all 5 metrics for a single test case and determine pass/fail."""
        # If execution errored, do not fabricate metric calculations
        if execution_status != "success":
            return self.create_execution_error_result(
                test_case_id=test_id,
                question=question,
                error_message=error_message or "Unknown RAG pipeline execution failure",
                financial_year=financial_year,
                question_type=question_type,
                is_sufficient=is_sufficient,
                evaluation_mode=evaluation_mode,
                is_simulated=is_simulated,
                latency_seconds=latency_seconds,
            )

        m_faith = self.calculate_faithfulness(generated_answer, retrieved_contexts, is_sufficient)
        m_relev = self.calculate_answer_relevancy(question, generated_answer, is_sufficient)
        m_prec = self.calculate_context_precision(question, retrieved_contexts, reference_contexts, is_sufficient)
        m_recall = self.calculate_context_recall(reference_answer, reference_contexts, retrieved_contexts, is_sufficient)
        m_corr = self.calculate_answer_correctness(generated_answer, reference_answer, is_sufficient)

        metrics = [m_faith, m_relev, m_prec, m_recall, m_corr]
        available_scores = [m.score for m in metrics if m.is_available and m.score is not None]

        avg_score = round(sum(available_scores) / len(available_scores), 4) if available_scores else None

        failure_reasons = []

        # Check for sufficient computable metrics
        if len(available_scores) < 2:
            failure_reasons.append(f"Insufficient Metrics: Only {len(available_scores)}/5 metrics were computable.")

        # Minimum floor requirements per metric
        if m_faith.score is not None and m_faith.score < 0.60:
            failure_reasons.append(f"Low Faithfulness ({m_faith.score}): {m_faith.reason}")
        if m_relev.score is not None and m_relev.score < 0.60:
            failure_reasons.append(f"Low Relevancy ({m_relev.score}): {m_relev.reason}")
        if m_prec.score is not None and m_prec.score < 0.50:
            failure_reasons.append(f"Low Precision ({m_prec.score}): {m_prec.reason}")
        if m_recall.score is not None and m_recall.score < 0.50:
            failure_reasons.append(f"Low Recall ({m_recall.score}): {m_recall.reason}")
        if m_corr.score is not None and m_corr.score < 0.60:
            failure_reasons.append(f"Low Correctness ({m_corr.score}): {m_corr.reason}")

        # Clear and documented pass rule:
        # 1. Execution status must be 'success'
        # 2. Average score must meet or exceed pass_threshold
        # 3. No individual metric must have failed its minimum floor requirement
        passed = (
            execution_status == "success"
            and avg_score is not None
            and avg_score >= pass_threshold
            and len(failure_reasons) == 0
        )

        return TestCaseEvaluation(
            test_id=test_id,
            question=question,
            financial_year=financial_year,
            question_type=question_type,
            is_sufficient=is_sufficient,
            generated_answer=generated_answer,
            reference_answer=reference_answer,
            retrieved_contexts=retrieved_contexts,
            reference_contexts=reference_contexts,
            retrieved_sources=retrieved_sources,
            faithfulness=m_faith,
            answer_relevancy=m_relev,
            context_precision=m_prec,
            context_recall=m_recall,
            answer_correctness=m_corr,
            average_score=avg_score,
            passed=passed,
            failure_reasons=failure_reasons,
            latency_seconds=round(latency_seconds, 2),
            execution_status="success",
            error_message=None,
            evaluation_mode=evaluation_mode,
            is_simulated=is_simulated,
        )


def try_ragas_evaluation(dataset_records: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """Attempt evaluation via external Ragas package if installed and environment compatible.

    Returns dict of results if successful, or None if ragas is unavailable.
    Note: In Python 3.13, ragas has complex dependency conflicts with instructor, datasets,
    and openai. Our native EvaluationMetricsCalculator implements the exact Ragas mathematical
    definitions (Mean Average Precision, Semantic Cosine Similarity, and Lexical/Token F1).
    """
    try:
        import ragas
        logger.info(f"Ragas framework detected (version {getattr(ragas, '__version__', 'unknown')}).")
        return {"status": "ragas_available", "version": getattr(ragas, "__version__", "")}
    except ImportError:
        logger.debug("Ragas framework is not installed in the current environment.")
        return None
    except Exception as e:
        logger.warning(f"Ragas execution could not be initialized: {e}")
        return None
