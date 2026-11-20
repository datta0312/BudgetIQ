"""Benchmark live response time comparison: Cache Miss vs Cache Hit.

Measures actual wall-clock latency for:
1. Cache Miss: Full two-stage RAG pipeline (ChromaDB top-20 -> Cross-Encoder top-6 -> Groq LLM).
2. Cache Hit: Instant retrieval from application response cache.
"""

import sys
import time
import json
from pathlib import Path

# Add backend directory to sys.path
backend_dir = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(backend_dir))

from services.chat_service import generate_rag_chat_response
from caching.cache_service import get_cache_instance

def run_benchmark():
    cache = get_cache_instance()
    cache.clear()

    question = "What is the capital expenditure and infrastructure focus in Budget 2026-27?"
    fy = "2026-27"

    print("=" * 65)
    print("BUDGETIQ RESPONSE CACHE LATENCY BENCHMARK")
    print("=" * 65)
    print(f"Query: '{question}'")
    print(f"Financial Year Filter: {fy}")
    print("-" * 65)

    # 1. First Request: Cache Miss
    print("\n[1] Executing First Request (Expecting Cache Miss)...")
    t0 = time.perf_counter()
    resp1 = generate_rag_chat_response(question=question, financial_year=fy, use_cache=True)
    t_miss = time.perf_counter() - t0

    print(f"    Status: {'CACHE HIT' if resp1.get('cache_hit') else 'CACHE MISS'}")
    print(f"    Elapsed Time: {t_miss:.4f}s")
    print(f"    Sources Retrieved & Reranked: {len(resp1.get('sources', []))}")
    print(f"    Answer Preview: {resp1.get('answer', '')[:120]}...")

    # 2. Second Request: Cache Hit
    print("\n[2] Executing Repeat Request (Expecting Cache Hit)...")
    t0 = time.perf_counter()
    resp2 = generate_rag_chat_response(question=question, financial_year=fy, use_cache=True)
    t_hit = time.perf_counter() - t0

    print(f"    Status: {'CACHE HIT' if resp2.get('cache_hit') else 'CACHE MISS'}")
    print(f"    Elapsed Time: {t_hit:.4f}s")
    print(f"    Sources Preserved: {len(resp2.get('sources', []))}")

    # 3. Third Request: Different Financial Year -> Must Miss!
    print("\n[3] Executing Query with Different Financial Year (2025-26, Expecting Cache Miss)...")
    t0 = time.perf_counter()
    resp3 = generate_rag_chat_response(question=question, financial_year="2025-26", use_cache=True)
    t_diff_fy = time.perf_counter() - t0
    print(f"    Status: {'CACHE HIT' if resp3.get('cache_hit') else 'CACHE MISS'}")
    print(f"    Elapsed Time: {t_diff_fy:.4f}s")

    # 4. Summary Table
    print("\n" + "=" * 65)
    print("PERFORMANCE COMPARISON SUMMARY")
    print("=" * 65)
    print(f"{'Request Type':<32} | {'Status':<12} | {'Latency':<12}")
    print("-" * 65)
    print(f"{'1. First query (cold)':<32} | {'MISS':<12} | {t_miss*1000:>8.2f} ms")
    print(f"{'2. Repeat identical query':<32} | {'HIT':<12} | {t_hit*1000:>8.2f} ms")
    print(f"{'3. Different FY filter (2025-26)':<32} | {'MISS':<12} | {t_diff_fy*1000:>8.2f} ms")
    print("-" * 65)
    speedup = (t_miss / t_hit) if t_hit > 0 else float('inf')
    print(f"Speedup Factor on Cache Hit: {speedup:.1f}x faster ({((t_miss - t_hit)/t_miss)*100:.1f}% latency reduction)")

    metrics = cache.get_metrics()
    print(f"\nCache Metrics: {metrics}")
    print("=" * 65)

if __name__ == "__main__":
    run_benchmark()
