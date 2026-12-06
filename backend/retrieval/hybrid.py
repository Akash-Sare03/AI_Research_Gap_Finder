from typing import List, Dict, Any, Optional
from rank_bm25 import BM25Okapi
from ..core.embeddings import EmbeddingService
from ..vectorstore.chroma_store import ChromaStore
from ..core.config import Config
from ..security.retrieval_guard import retrieval_guard


class HybridRetriever:
    """Hybrid retrieval combining semantic and keyword search with user workspace isolation."""

    def __init__(self, vectorstore: Optional[ChromaStore] = None, embedder: Optional[EmbeddingService] = None):
        self.embedder = embedder or EmbeddingService()
        self.vectorstore = vectorstore or ChromaStore()
        self.top_k = Config.TOP_K
        self.semantic_weight = Config.HYBRID_WEIGHT_SEMANTIC
        self.keyword_weight = Config.HYBRID_WEIGHT_KEYWORD

    def retrieve(
        self,
        query: str,
        top_k: int = None,
        user_id: Optional[str] = None,
        paper_id: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Retrieve using hybrid search strictly scoped to authorized user & optional paper_id."""
        if top_k is None:
            top_k = self.top_k

        candidate_count = top_k * 3
        semantic_results = self._semantic_search(query, candidate_count, user_id=user_id, paper_id=paper_id)
        keyword_results = self._keyword_search(query, candidate_count, user_id=user_id, paper_id=paper_id)
        combined = self._combine_results(semantic_results, keyword_results)

        validated = retrieval_guard.authorize_paper_chunks(
            combined[:top_k],
            user_id=user_id or "guest",
            paper_id=paper_id,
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

        tokenized_chunks = [chunk["text"].split() for chunk in all_chunks]
        bm25 = BM25Okapi(tokenized_chunks)

        scores = bm25.get_scores(query.split())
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

    def _combine_results(self, semantic_results: List[Dict[str, Any]], keyword_results: List) -> List[Dict[str, Any]]:
        """Combine semantic and keyword results."""
        semantic_scores = self._normalize_scores([1.0 - r.get("distance", 0) for r in semantic_results])

        keyword_scores = []
        for r in keyword_results:
            if isinstance(r, tuple):
                keyword_scores.append(r[1])
            else:
                keyword_scores.append(0)
        keyword_scores = self._normalize_scores(keyword_scores)

        combined = []
        for i, result in enumerate(semantic_results):
            if i < len(semantic_scores):
                score = self.semantic_weight * semantic_scores[i]
                combined.append({**result, "score": score, "source": "semantic"})

        for i, result in enumerate(keyword_results):
            if isinstance(result, tuple):
                chunk = result[0]
                if i < len(keyword_scores):
                    score = self.keyword_weight * keyword_scores[i]
                    combined.append({**chunk, "score": score, "source": "keyword"})

        combined.sort(key=lambda x: x["score"], reverse=True)

        seen = set()
        deduplicated = []
        for result in combined:
            if result["id"] not in seen:
                seen.add(result["id"])
                deduplicated.append(result)
        return deduplicated

    def _normalize_scores(self, scores: List[float]) -> List[float]:
        """Normalize scores to [0, 1] range."""
        if not scores:
            return []
        min_score = min(scores)
        max_score = max(scores)
        if max_score == min_score:
            return [1.0] * len(scores)
        return [(s - min_score) / (max_score - min_score) for s in scores]
