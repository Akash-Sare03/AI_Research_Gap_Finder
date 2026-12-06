from typing import List, Dict, Any, Optional
from ..core.embeddings import EmbeddingService
from ..vectorstore.chroma_store import ChromaStore
from ..core.config import Config
from ..security.retrieval_guard import retrieval_guard


class Retriever:
    """Retrieve relevant chunks from the vector store with strict user isolation."""

    def __init__(self, vectorstore: Optional[ChromaStore] = None, embedder: Optional[EmbeddingService] = None):
        self.embedder = embedder or EmbeddingService()
        self.vectorstore = vectorstore or ChromaStore()
        self.top_k = Config.TOP_K

    def retrieve(self, query: str, top_k: int = None, user_id: Optional[str] = None) -> List[Dict[str, Any]]:
        """Retrieve relevant chunks for a query scoped to requesting user."""
        if top_k is None:
            top_k = self.top_k
        eff_user = user_id if user_id is not None else "guest"
        query_embedding = self.embedder.embed_text(query)
        results = self.vectorstore.search(query_embedding, top_k, user_id=eff_user)
        return retrieval_guard.authorize_paper_chunks(results, user_id=eff_user).authorized_chunks

    def retrieve_from_paper(
        self, query: str, paper_id: str, top_k: int = 5, user_id: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        """Retrieve chunks from a specific paper authorized for requesting user."""
        eff_user = user_id if user_id is not None else "guest"
        query_embedding = self.embedder.embed_text(query)
        results = self.vectorstore.search_with_filter(
            query_embedding,
            {"paper_id": paper_id},
            top_k,
            user_id=eff_user,
        )
        return retrieval_guard.authorize_paper_chunks(results, user_id=eff_user, paper_id=paper_id).authorized_chunks

    def retrieve_multi_paper(
        self, query: str, top_k: int = None, user_id: Optional[str] = None
    ) -> Dict[str, List[Dict[str, Any]]]:
        """Retrieve chunks from multiple user-authorized papers with diversity."""
        if top_k is None:
            top_k = self.top_k
        eff_user = user_id if user_id is not None else "guest"
        paper_ids = self.vectorstore.get_paper_ids(user_id=eff_user)

        results_by_paper = {}
        remaining = top_k

        for paper_id in paper_ids:
            if remaining <= 0:
                break
            paper_results = self.retrieve_from_paper(query, paper_id, min(3, remaining), user_id=eff_user)
            if paper_results:
                results_by_paper[paper_id] = paper_results
                remaining -= len(paper_results)

        return results_by_paper
