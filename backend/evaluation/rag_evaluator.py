"""Retrieval and citation grounding evaluator for ScrutinAI hybrid RAG."""

import re
import time
from typing import Any, Dict, List


class RAGEvaluator:
    """Evaluates retrieval relevance, table/numeric recall, and citation page validity."""

    def evaluate_retrieval_queries(
        self,
        retriever: Any,
        queries_with_expected_tokens: List[Dict[str, Any]],
        user_id: str,
        paper_id: str,
        top_k: int = 8,
    ) -> Dict[str, Any]:
        results: List[Dict[str, Any]] = []
        hit_count = 0
        total_ms = 0.0

        for item in queries_with_expected_tokens:
            q = item["query"]
            expected = [t.lower() for t in item.get("expected_tokens", [])]
            t0 = time.perf_counter()
            chunks = retriever.retrieve(q, top_k=top_k, user_id=user_id, paper_id=paper_id)
            elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)
            total_ms += elapsed_ms

            combined = " ".join(str(c.get("text", "")).lower() for c in chunks)
            matched = [t for t in expected if t in combined]
            recall = len(matched) / max(1, len(expected))
            passed = recall >= 0.5
            if passed:
                hit_count += 1
            results.append({
                "query": q,
                "intent": retriever.classify_query_intent(q) if hasattr(retriever, "classify_query_intent") else "unknown",
                "retrieved_chunks": len(chunks),
                "matched_tokens": matched,
                "token_recall": round(recall, 3),
                "latency_ms": elapsed_ms,
                "passed": passed,
            })

        return {
            "total_queries": len(queries_with_expected_tokens),
            "passed_queries": hit_count,
            "query_pass_rate": round(hit_count / max(1, len(queries_with_expected_tokens)), 3),
            "avg_latency_ms": round(total_ms / max(1, len(queries_with_expected_tokens)), 2),
            "details": results,
        }

    @staticmethod
    def evaluate_citation_bounds(response_text: str, total_pages: int) -> Dict[str, Any]:
        cited = [int(m) for m in re.findall(r"\[Page\s+(\d+)\]", response_text or "", re.IGNORECASE)]
        invalid = [p for p in cited if p < 1 or (total_pages > 0 and p > total_pages)]
        return {
            "total_citations": len(cited),
            "invalid_citations": invalid,
            "all_citations_in_bounds": len(invalid) == 0,
        }
