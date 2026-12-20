from typing import List, Dict, Any, Optional
import re
from rank_bm25 import BM25Okapi
from ..core.embeddings import EmbeddingService
from ..vectorstore.chroma_store import ChromaStore
from ..core.config import Config
from ..security.retrieval_guard import retrieval_guard


class HybridRetriever:
    """Hybrid retrieval combining semantic and BM25 keyword search with query-intent table/section boosting."""

    def __init__(self, vectorstore: Optional[ChromaStore] = None, embedder: Optional[EmbeddingService] = None):
        self.embedder = embedder or EmbeddingService()
        self.vectorstore = vectorstore or ChromaStore()
        self.top_k = Config.TOP_K
        self.semantic_weight = Config.HYBRID_WEIGHT_SEMANTIC
        self.keyword_weight = Config.HYBRID_WEIGHT_KEYWORD

    @staticmethod
    def classify_query_intent(query: str) -> str:
        """Classify query intent for retrieval strategy routing."""
        q = (query or "").lower()
        if any(
            k in q
            for k in [
                "mae", "wape", "rmse", "mse", "p-value", "p =", "confidence interval",
                "hyperparameter", "parameter", "trees", "learning rate", "depth",
                "ablation", "table", "stockout", "surplus", "rounding", "rounded",
                "sample size", "dataset size", "observations", "percent", "%", "metric",
                "numeric", "calculate", "difference", "improvement", "reduction",
                "how many", "statistically significant",
            ]
        ):
            return "numerical"
        if any(k in q for k in ["limitation", "weakness", "drawback", "threat", "validity", "synthetic", "caveat", "flaw"]):
            return "limitation"
        if any(k in q for k in ["method", "methodology", "model", "algorithm", "architecture", "split", "baseline", "setup", "design"]):
            return "methodology"
        if any(k in q for k in ["literature", "related work", "reference", "citation", "compare", "prior work"]):
            return "literature"
        if any(k in q for k in ["gap", "hypothesis", "novel", "future work", "opportunity", "extension", "research question"]):
            return "hypothesis"
        return "general"

    def retrieve(
        self,
        query: str,
        top_k: int = None,
        user_id: Optional[str] = None,
        paper_id: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Retrieve using query-intent hybrid search strictly scoped to authorized user & optional paper_id."""
        if top_k is None:
            top_k = self.top_k

        eff_user = retrieval_guard.normalize_user_scope(user_id)
        intent = self.classify_query_intent(query)
        candidate_count = top_k * 3
        semantic_results = self._semantic_search(query, candidate_count, user_id=eff_user, paper_id=paper_id)
        keyword_results = self._keyword_search(query, candidate_count, user_id=eff_user, paper_id=paper_id)
        combined = self._combine_results(semantic_results, keyword_results, intent=intent, query=query)

        validated = retrieval_guard.authorize_paper_chunks(
            combined[:top_k],
            user_id=eff_user,
            paper_id=paper_id if paper_id != "all" else None,
        )
        return validated.authorized_chunks

    def _semantic_search(
        self,
        query: str,
        top_k: int,
        user_id: Optional[str] = None,
        paper_id: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Perform user-scoped semantic search."""
        query_embedding = self.embedder.embed_text(query)
        eff_user = user_id if user_id is not None else "guest"
        if paper_id and paper_id != "all":
            return self.vectorstore.search_with_filter(
                query_embedding,
                {"paper_id": paper_id},
                top_k=top_k,
                user_id=eff_user,
            )
        return self.vectorstore.search(query_embedding, top_k=top_k, user_id=eff_user)

    @staticmethod
    def _tokenize(text: str) -> List[str]:
        return re.findall(r"[a-zA-Z0-9_.\-%]+", (text or "").lower())

    def _keyword_search(
        self,
        query: str,
        top_k: int,
        user_id: Optional[str] = None,
        paper_id: Optional[str] = None,
    ) -> List[Any]:
        """Perform user-scoped keyword search using BM25."""
        all_chunks = self._get_all_chunks(user_id=user_id, paper_id=paper_id)
        if not all_chunks:
            return []

        tokenized_chunks = [self._tokenize(chunk.get("text", "")) or ["empty"] for chunk in all_chunks]
        bm25 = BM25Okapi(tokenized_chunks)

        scores = bm25.get_scores(self._tokenize(query))
        scored_chunks = list(zip(all_chunks, scores))
        scored_chunks.sort(key=lambda x: x[1], reverse=True)
        return scored_chunks[:top_k]

    def _get_all_chunks(self, user_id: Optional[str] = None, paper_id: Optional[str] = None) -> List[Dict[str, Any]]:
        """Get user-authorized chunks for BM25 keyword indexing."""
        eff_user = user_id if user_id is not None else "guest"
        if paper_id and paper_id != "all":
            return self.vectorstore.get_paper_chunks(paper_id, user_id=eff_user)

        results = self.vectorstore.collection.get(include=["documents", "metadatas"])
        chunks = []
        if results and results.get("ids"):
            for i, doc_id in enumerate(results["ids"]):
                meta = results["metadatas"][i] or {}
                if not retrieval_guard.is_owner_authorized(meta.get("user_id"), eff_user):
                    continue
                chunks.append(
                    {
                        "id": doc_id,
                        "text": results["documents"][i],
                        "metadata": meta,
                    }
                )
        return chunks

    @staticmethod
    def _intent_boost(chunk: Dict[str, Any], intent: str, query: str) -> float:
        """Compute deterministic structural reranking boost based on metadata & query intent."""
        meta = chunk.get("metadata") or {}
        section = str(meta.get("section_heading") or "").lower()
        chunk_type = str(meta.get("chunk_type") or "").lower()
        has_numbers = bool(meta.get("has_numbers"))
        text_low = str(chunk.get("text") or "").lower()

        boost = 0.0
        if intent == "numerical":
            if chunk_type == "table":
                boost += 0.35
            if has_numbers:
                boost += 0.20
            query_terms = [
                t for t in re.findall(r"[a-z0-9]{2,}", (query or "").lower())
                if t not in {"what", "were", "does", "with", "this", "paper", "from", "the"}
            ]
            if query_terms:
                hits = sum(1 for t in query_terms if t in text_low)
                boost += min(0.30, hits * 0.08)
        elif intent == "limitation":
            if any(k in section for k in ("limitation", "discussion", "threat", "validity", "conclusion", "future")):
                boost += 0.30
            if any(k in text_low for k in ("limitation", "synthetic", "simulated", "caveat", "future work")):
                boost += 0.15
        elif intent == "methodology":
            if any(k in section for k in ("method", "model", "experiment", "design", "data", "setup")):
                boost += 0.30
            if any(k in text_low for k in ("depth", "learning rate", "split", "baseline", "trees", "rolling")):
                boost += 0.15
        elif intent == "literature":
            if any(k in section for k in ("related", "literature", "reference", "introduction")):
                boost += 0.25
        elif intent == "hypothesis":
            if any(k in section for k in ("future", "discussion", "conclusion", "gap", "limitation")):
                boost += 0.25
        return boost

    def _combine_results(
        self,
        semantic_results: List[Dict[str, Any]],
        keyword_results: List,
        intent: str = "general",
        query: str = "",
    ) -> List[Dict[str, Any]]:
        """Combine semantic and keyword results with intent-aware weights and structural reranking."""
        semantic_scores = self._normalize_scores([1.0 - r.get("distance", 0) for r in semantic_results])

        keyword_scores = []
        for r in keyword_results:
            if isinstance(r, tuple):
                keyword_scores.append(r[1])
            else:
                keyword_scores.append(0)
        keyword_scores = self._normalize_scores(keyword_scores)

        sem_w = 0.50 if intent == "numerical" else self.semantic_weight
        kw_w = 0.50 if intent == "numerical" else self.keyword_weight

        merged: Dict[str, Dict[str, Any]] = {}
        for i, result in enumerate(semantic_results):
            if i < len(semantic_scores):
                cid = result["id"]
                score = sem_w * semantic_scores[i] + self._intent_boost(result, intent, query)
                merged[cid] = {**result, "score": score, "source": "semantic", "retrieval_intent": intent}

        for i, result in enumerate(keyword_results):
            if isinstance(result, tuple):
                chunk = result[0]
                if i < len(keyword_scores):
                    cid = chunk["id"]
                    kw_score = kw_w * keyword_scores[i]
                    if cid in merged:
                        merged[cid]["score"] += kw_score
                        merged[cid]["source"] = "hybrid"
                    else:
                        score = kw_score + self._intent_boost(chunk, intent, query)
                        merged[cid] = {**chunk, "score": score, "source": "keyword", "retrieval_intent": intent}

        ranked = list(merged.values())
        ranked.sort(key=lambda x: x["score"], reverse=True)
        return ranked

    def _normalize_scores(self, scores: List[float]) -> List[float]:
        """Normalize scores to [0, 1] range."""
        if not scores:
            return []
        min_score = min(scores)
        max_score = max(scores)
        if max_score == min_score:
            return [1.0] * len(scores)
        return [(s - min_score) / (max_score - min_score) for s in scores]
