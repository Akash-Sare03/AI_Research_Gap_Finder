from typing import List, Dict, Any, Optional
import os
import json
import sqlite3
from pathlib import Path
from ..core.config import Config
from ..security.retrieval_guard import retrieval_guard


class LightweightCollection:
    """Emulates ChromaDB Collection interface for serverless / zero-C++ environments."""

    def __init__(self, store):
        self.store = store

    def get(self, where: Optional[Dict[str, Any]] = None, limit: Optional[int] = None, include: Optional[List[str]] = None):
        return self.store._collection_get(where=where, limit=limit, include=include)

    def count(self) -> int:
        return self.store.count_chunks()

    def delete(self, where: Optional[Dict[str, Any]] = None):
        return self.store._collection_delete(where=where)

    def upsert(self, ids: List[str], embeddings: List[List[float]], metadatas: List[Dict[str, Any]], documents: List[str]):
        chunks = []
        for i in range(len(ids)):
            chunks.append(
                {
                    "id": ids[i],
                    "embedding": embeddings[i],
                    "metadata": metadatas[i],
                    "text": documents[i],
                }
            )
        return self.store.add_chunks(chunks)

    def query(
        self,
        query_embeddings: List[List[float]],
        n_results: int = 10,
        where: Optional[Dict[str, Any]] = None,
        include: Optional[List[str]] = None,
    ):
        q_emb = query_embeddings[0] if query_embeddings else []
        if where:
            chunks = self.store.search_with_filter(q_emb, where, top_k=n_results)
        else:
            chunks = self.store.search(q_emb, top_k=n_results)
        return {
            "ids": [[c["id"] for c in chunks]],
            "documents": [[c["text"] for c in chunks]],
            "metadatas": [[c["metadata"] for c in chunks]],
            "distances": [[c["distance"] for c in chunks]],
        }


class LightweightVectorStore:
    """Pure-Python SQLite vector store designed for serverless environments (e.g. Vercel).
    Requires zero C++ compilation and enforces strict per-user workspace isolation."""

    def __init__(self, persist_dir: str):
        self.persist_dir = persist_dir
        Path(self.persist_dir).mkdir(parents=True, exist_ok=True)
        self.db_path = os.path.join(self.persist_dir, "lightweight_store.db")
        self._init_db()
        self.collection = LightweightCollection(self)

    def _get_conn(self):
        return sqlite3.connect(self.db_path)

    def _init_db(self):
        with self._get_conn() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS chunks (
                    id TEXT PRIMARY KEY,
                    paper_id TEXT,
                    user_id TEXT,
                    file_hash TEXT,
                    document TEXT,
                    metadata_json TEXT,
                    embedding_json TEXT
                )
            """
            )
            conn.execute("CREATE INDEX IF NOT EXISTS idx_paper ON chunks(paper_id)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_user ON chunks(user_id)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_hash ON chunks(file_hash)")

    def add_chunks(self, chunks: List[Dict[str, Any]]) -> List[str]:
        ids = []
        with self._get_conn() as conn:
            for ch in chunks:
                cid = ch["id"]
                meta = ch.get("metadata", {})
                pid = meta.get("paper_id", "")
                uid = meta.get("user_id", "guest")
                fhash = meta.get("file_hash", "")
                doc = ch.get("text", "")
                emb = ch.get("embedding", [])
                conn.execute(
                    "INSERT OR REPLACE INTO chunks VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (cid, pid, uid, fhash, doc, json.dumps(meta), json.dumps(emb)),
                )
                ids.append(cid)
        return ids

    def search(self, query_embedding: List[float], top_k: int = 10, user_id: Optional[str] = None) -> List[Dict[str, Any]]:
        return self.search_with_filter(query_embedding, filter_dict=None, top_k=top_k, user_id=user_id)

    def search_with_filter(
        self,
        query_embedding: List[float],
        filter_dict: Optional[Dict[str, Any]] = None,
        top_k: int = 10,
        user_id: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        with self._get_conn() as conn:
            cur = conn.cursor()
            if filter_dict and "paper_id" in filter_dict:
                cur.execute(
                    "SELECT id, document, metadata_json, embedding_json FROM chunks WHERE paper_id = ?",
                    (filter_dict["paper_id"],),
                )
            else:
                cur.execute("SELECT id, document, metadata_json, embedding_json FROM chunks")
            rows = cur.fetchall()

        eff_user = user_id
        if eff_user is None and filter_dict and "user_id" in filter_dict:
            eff_user = filter_dict["user_id"]

        scored = []
        for row in rows:
            cid, doc, meta_str, emb_str = row
            meta = json.loads(meta_str) if meta_str else {}
            if eff_user is not None and not retrieval_guard.is_owner_authorized(meta.get("user_id"), eff_user):
                continue
            try:
                emb = json.loads(emb_str)
                dot = sum(a * b for a, b in zip(query_embedding, emb))
                dist = max(0.0, 1.0 - dot)
            except Exception:
                dist = 1.0

            scored.append(
                {
                    "id": cid,
                    "text": doc,
                    "metadata": meta,
                    "distance": dist,
                }
            )

        scored.sort(key=lambda x: x["distance"])
        return scored[:top_k]

    def delete_paper(self, paper_id: str, user_id: Optional[str] = None) -> bool:
        scope = retrieval_guard.normalize_user_scope(user_id)
        with self._get_conn() as conn:
            cur = conn.cursor()
            cur.execute("SELECT id, metadata_json FROM chunks WHERE paper_id = ?", (paper_id,))
            rows = cur.fetchall()
            ids_to_delete = []
            for cid, meta_str in rows:
                meta = json.loads(meta_str) if meta_str else {}
                if retrieval_guard.is_owner_authorized(meta.get("user_id"), scope):
                    ids_to_delete.append(cid)
            if not ids_to_delete:
                return False
            for cid in ids_to_delete:
                conn.execute("DELETE FROM chunks WHERE id = ?", (cid,))
            return True

    def get_paper_ids(self, user_id: Optional[str] = None) -> List[str]:
        if user_id is None:
            with self._get_conn() as conn:
                cur = conn.cursor()
                cur.execute("SELECT DISTINCT paper_id FROM chunks WHERE paper_id IS NOT NULL AND paper_id != ''")
                return [r[0] for r in cur.fetchall()]
        return [p["paper_id"] for p in self.get_all_papers_metadata(user_id=user_id)]

    def get_paper_chunks(self, paper_id: str, user_id: Optional[str] = None, limit: Optional[int] = None) -> List[Dict[str, Any]]:
        with self._get_conn() as conn:
            cur = conn.cursor()
            cur.execute("SELECT id, document, metadata_json FROM chunks WHERE paper_id = ?", (paper_id,))
            rows = cur.fetchall()

        results = []
        for cid, doc, meta_str in rows:
            meta = json.loads(meta_str) if meta_str else {}
            if not retrieval_guard.is_owner_authorized(meta.get("user_id"), user_id):
                continue
            results.append({"id": cid, "text": doc, "metadata": meta})
            if limit and len(results) >= limit:
                break
        return results

    def paper_exists_for_other_user(self, paper_id: str, user_id: Optional[str] = None) -> bool:
        with self._get_conn() as conn:
            cur = conn.cursor()
            cur.execute("SELECT metadata_json FROM chunks WHERE paper_id = ?", (paper_id,))
            rows = cur.fetchall()
        if not rows:
            return False
        for (meta_str,) in rows:
            meta = json.loads(meta_str) if meta_str else {}
            if retrieval_guard.is_owner_authorized(meta.get("user_id"), user_id):
                return False
        return True

    def get_all_papers_metadata(self, user_id: Optional[str] = None) -> List[Dict[str, Any]]:
        with self._get_conn() as conn:
            cur = conn.cursor()
            cur.execute("SELECT metadata_json FROM chunks")
            rows = cur.fetchall()

        papers_map = {}
        for row in rows:
            if not row[0]:
                continue
            meta = json.loads(row[0])
            pid = meta.get("paper_id")
            if not pid:
                continue

            paper_user = meta.get("user_id")
            if not retrieval_guard.is_owner_authorized(paper_user, user_id):
                continue

            if pid not in papers_map:
                papers_map[pid] = {
                    "paper_id": pid,
                    "file_name": meta.get("file_name", f"{pid}.pdf"),
                    "title": meta.get("title") or pid,
                    "authors": meta.get("authors", ""),
                    "year": meta.get("year", ""),
                    "total_pages": meta.get("total_pages", 1),
                    "file_hash": meta.get("file_hash", ""),
                    "chunk_count": 0,
                    "user_id": paper_user or "guest",
                    "indexed_at": meta.get("indexed_at", ""),
                }
            papers_map[pid]["chunk_count"] += 1

        return list(papers_map.values())

    def get_all_papers(self, user_id: Optional[str] = None) -> List[Dict[str, Any]]:
        return self.get_all_papers_metadata(user_id=user_id)

    def find_paper_by_hash(self, file_hash: str, user_id: Optional[str] = None) -> Optional[Dict[str, Any]]:
        if not file_hash:
            return None
        with self._get_conn() as conn:
            cur = conn.cursor()
            cur.execute("SELECT metadata_json FROM chunks WHERE file_hash = ?", (file_hash,))
            rows = cur.fetchall()

        if rows:
            matched_rows = 0
            first_meta = None
            for (meta_str,) in rows:
                meta = json.loads(meta_str)
                if retrieval_guard.is_owner_authorized(meta.get("user_id"), user_id):
                    matched_rows += 1
                    if first_meta is None:
                        first_meta = meta
            if first_meta:
                return {
                    "paper_id": first_meta.get("paper_id"),
                    "file_name": first_meta.get("file_name"),
                    "title": first_meta.get("title"),
                    "file_hash": file_hash,
                    "chunk_count": matched_rows,
                    "user_id": first_meta.get("user_id"),
                }
        return None

    def count_chunks(self) -> int:
        with self._get_conn() as conn:
            cur = conn.cursor()
            cur.execute("SELECT COUNT(*) FROM chunks")
            return cur.fetchone()[0]

    def _collection_get(
        self, where: Optional[Dict[str, Any]] = None, limit: Optional[int] = None, include: Optional[List[str]] = None
    ):
        sql = "SELECT id, document, metadata_json FROM chunks"
        params = []
        if where:
            clauses = []
            if "paper_id" in where:
                clauses.append("paper_id = ?")
                params.append(where["paper_id"])
            if "file_hash" in where:
                clauses.append("file_hash = ?")
                params.append(where["file_hash"])
            if "user_id" in where:
                clauses.append("user_id = ?")
                params.append(where["user_id"])
            if clauses:
                sql += " WHERE " + " AND ".join(clauses)
        if limit:
            sql += f" LIMIT {int(limit)}"

        with self._get_conn() as conn:
            cur = conn.cursor()
            cur.execute(sql, tuple(params))
            rows = cur.fetchall()

        ids = [r[0] for r in rows]
        docs = [r[1] for r in rows]
        metas = [json.loads(r[2]) if r[2] else {} for r in rows]
        return {"ids": ids, "documents": docs, "metadatas": metas}

    def _collection_delete(self, where: Optional[Dict[str, Any]] = None):
        if not where:
            return
        sql = "DELETE FROM chunks"
        params = []
        clauses = []
        if "paper_id" in where:
            clauses.append("paper_id = ?")
            params.append(where["paper_id"])
        if "user_id" in where:
            clauses.append("user_id = ?")
            params.append(where["user_id"])
        if clauses:
            sql += " WHERE " + " AND ".join(clauses)
            with self._get_conn() as conn:
                conn.execute(sql, tuple(params))


class ChromaStore:
    """Vector database using ChromaDB (or LightweightVectorStore fallback) with strict user isolation."""

    def __init__(self):
        self.persist_dir = Config.VECTOR_DB_PATH
        Path(self.persist_dir).mkdir(parents=True, exist_ok=True)
        self._fallback = None
        self._is_lightweight = False

        try:
            import chromadb
            from chromadb.config import Settings

            self.client = chromadb.PersistentClient(
                path=self.persist_dir,
                settings=Settings(anonymized_telemetry=False),
            )
            self.collection_name = "research_papers"
            self._ensure_collection()
        except Exception:
            self._fallback = LightweightVectorStore(self.persist_dir)
            self.collection = self._fallback.collection
            self._is_lightweight = True

    def _ensure_collection(self):
        """Create collection if it doesn't exist."""
        try:
            self.collection = self.client.get_collection(self.collection_name)
        except Exception:
            self.collection = self.client.create_collection(
                name=self.collection_name,
                metadata={"hnsw:space": "cosine"},
            )

    def add_chunks(self, chunks: List[Dict[str, Any]]) -> List[str]:
        if self._is_lightweight:
            return self._fallback.add_chunks(chunks)
        ids = [chunk["id"] for chunk in chunks]
        embeddings = [chunk["embedding"] for chunk in chunks]
        metadatas = [chunk["metadata"] for chunk in chunks]
        documents = [chunk["text"] for chunk in chunks]

        self.collection.upsert(
            ids=ids,
            embeddings=embeddings,
            metadatas=metadatas,
            documents=documents,
        )
        return ids

    def search(self, query_embedding: List[float], top_k: int = 10, user_id: Optional[str] = None) -> List[Dict[str, Any]]:
        if self._is_lightweight:
            return self._fallback.search(query_embedding, top_k=top_k, user_id=user_id)

        # Fetch wider candidate set when user isolation post-filtering is needed so top_k stays populated
        fetch_k = top_k if user_id is None else max(top_k * 3, 25)
        query_kwargs: Dict[str, Any] = {
            "query_embeddings": [query_embedding],
            "n_results": fetch_k,
            "include": ["documents", "metadatas", "distances"],
        }
        scope = retrieval_guard.normalize_user_scope(user_id) if user_id is not None else None
        if scope and scope != "guest":
            query_kwargs["where"] = {"user_id": scope}

        results = self.collection.query(**query_kwargs)
        chunks = []
        if results["ids"] and len(results["ids"][0]) > 0:
            for i, doc_id in enumerate(results["ids"][0]):
                meta = results["metadatas"][0][i] or {}
                if user_id is not None and not retrieval_guard.is_owner_authorized(meta.get("user_id"), user_id):
                    continue
                chunks.append(
                    {
                        "id": doc_id,
                        "text": results["documents"][0][i],
                        "metadata": meta,
                        "distance": results["distances"][0][i],
                    }
                )
                if len(chunks) >= top_k:
                    break
        return chunks

    def search_with_filter(
        self,
        query_embedding: List[float],
        filter_dict: Dict[str, Any],
        top_k: int = 10,
        user_id: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        if self._is_lightweight:
            return self._fallback.search_with_filter(query_embedding, filter_dict=filter_dict, top_k=top_k, user_id=user_id)

        where_clause = dict(filter_dict or {})
        scope = retrieval_guard.normalize_user_scope(user_id) if user_id is not None else None
        if scope and scope != "guest" and "user_id" not in where_clause:
            if len(where_clause) == 1:
                k, v = next(iter(where_clause.items()))
                where_clause = {"$and": [{k: v}, {"user_id": scope}]}

        fetch_k = top_k if (scope and scope != "guest") else max(top_k * 3, 25)
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=fetch_k,
            where=where_clause,
            include=["documents", "metadatas", "distances"],
        )
        chunks = []
        if results["ids"] and len(results["ids"][0]) > 0:
            for i, doc_id in enumerate(results["ids"][0]):
                meta = results["metadatas"][0][i] or {}
                if user_id is not None and not retrieval_guard.is_owner_authorized(meta.get("user_id"), user_id):
                    continue
                chunks.append(
                    {
                        "id": doc_id,
                        "text": results["documents"][0][i],
                        "metadata": meta,
                        "distance": results["distances"][0][i],
                    }
                )
                if len(chunks) >= top_k:
                    break
        return chunks

    def get_paper_chunks(
        self,
        paper_id: str,
        user_id: Optional[str] = None,
        limit: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        """Retrieve chunks for a specific paper strictly authorized for requesting user_id."""
        if self._is_lightweight:
            return self._fallback.get_paper_chunks(paper_id, user_id=user_id, limit=limit)

        scope = retrieval_guard.normalize_user_scope(user_id)
        where_clause: Dict[str, Any] = (
            {"$and": [{"paper_id": paper_id}, {"user_id": scope}]} if scope != "guest" else {"paper_id": paper_id}
        )
        try:
            results = self.collection.get(where=where_clause, include=["documents", "metadatas"])
        except Exception:
            results = self.collection.get(where={"paper_id": paper_id}, include=["documents", "metadatas"])

        chunks: List[Dict[str, Any]] = []
        if results and results.get("ids"):
            for i, doc_id in enumerate(results["ids"]):
                meta = (results.get("metadatas") or [{}])[i] or {}
                if not retrieval_guard.is_owner_authorized(meta.get("user_id"), scope):
                    continue
                chunks.append(
                    {
                        "id": doc_id,
                        "text": results["documents"][i],
                        "metadata": meta,
                    }
                )
                if limit and len(chunks) >= limit:
                    break
        return chunks

    def paper_exists_for_other_user(self, paper_id: str, user_id: Optional[str] = None) -> bool:
        """Check whether paper_id exists in store but is NOT owned by requesting user."""
        if self._is_lightweight:
            return self._fallback.paper_exists_for_other_user(paper_id, user_id=user_id)
        try:
            results = self.collection.get(where={"paper_id": paper_id}, include=["metadatas"])
            if not results or not results.get("ids"):
                return False
            for meta in results.get("metadatas") or []:
                if meta and retrieval_guard.is_owner_authorized(meta.get("user_id"), user_id):
                    return False
            return True
        except Exception:
            return False

    def delete_paper(self, paper_id: str, user_id: Optional[str] = None) -> bool:
        """Delete chunks for paper_id ONLY for records owned by user_id."""
        if self._is_lightweight:
            return self._fallback.delete_paper(paper_id, user_id=user_id)

        scope = retrieval_guard.normalize_user_scope(user_id)
        try:
            results = self.collection.get(where={"paper_id": paper_id}, include=["metadatas"])
            ids_to_delete = []
            if results and results.get("ids"):
                for i, doc_id in enumerate(results["ids"]):
                    meta = (results.get("metadatas") or [{}])[i] or {}
                    if retrieval_guard.is_owner_authorized(meta.get("user_id"), scope):
                        ids_to_delete.append(doc_id)
            if not ids_to_delete:
                return False
            self.collection.delete(ids=ids_to_delete)
            return True
        except Exception as e:
            print(f"Notice deleting paper {paper_id}: {e}")
            return False

    def get_paper_ids(self, user_id: Optional[str] = None) -> List[str]:
        if self._is_lightweight:
            return self._fallback.get_paper_ids(user_id=user_id)
        try:
            results = self.collection.get(include=["metadatas"])
            paper_ids = set()
            if results and results.get("metadatas"):
                for metadata in results["metadatas"]:
                    if not metadata or "paper_id" not in metadata:
                        continue
                    if user_id is not None and not retrieval_guard.is_owner_authorized(metadata.get("user_id"), user_id):
                        continue
                    paper_ids.add(metadata["paper_id"])
            return list(paper_ids)
        except Exception:
            return []

    def get_all_papers_metadata(self, user_id: Optional[str] = None) -> List[Dict[str, Any]]:
        if self._is_lightweight:
            return self._fallback.get_all_papers_metadata(user_id=user_id)
        try:
            results = self.collection.get(include=["metadatas"])
            papers_map = {}
            if results and results.get("metadatas"):
                for metadata in results["metadatas"]:
                    if not metadata or "paper_id" not in metadata:
                        continue
                    paper_user = metadata.get("user_id")
                    if not retrieval_guard.is_owner_authorized(paper_user, user_id):
                        continue

                    pid = metadata["paper_id"]
                    if pid not in papers_map:
                        papers_map[pid] = {
                            "paper_id": pid,
                            "file_name": metadata.get("file_name", f"{pid}.pdf"),
                            "title": metadata.get("title") or pid,
                            "authors": metadata.get("authors", ""),
                            "year": metadata.get("year", ""),
                            "total_pages": metadata.get("total_pages", 1),
                            "file_hash": metadata.get("file_hash", ""),
                            "chunk_count": 0,
                            "user_id": paper_user or "guest",
                            "indexed_at": metadata.get("indexed_at", ""),
                        }
                    papers_map[pid]["chunk_count"] += 1
            return list(papers_map.values())
        except Exception as e:
            print(f"Error getting papers metadata: {e}")
            return []

    def get_all_papers(self, user_id: Optional[str] = None) -> List[Dict[str, Any]]:
        return self.get_all_papers_metadata(user_id=user_id)

    def find_paper_by_hash(self, file_hash: str, user_id: Optional[str] = None) -> Optional[Dict[str, Any]]:
        if self._is_lightweight:
            return self._fallback.find_paper_by_hash(file_hash, user_id=user_id)
        if not file_hash:
            return None
        try:
            results = self.collection.get(where={"file_hash": file_hash}, include=["metadatas"])
            if results and results.get("ids") and len(results["ids"]) > 0:
                matched_count = 0
                first_meta = None
                for meta in results["metadatas"]:
                    if retrieval_guard.is_owner_authorized(meta.get("user_id"), user_id):
                        matched_count += 1
                        if first_meta is None:
                            first_meta = meta
                if first_meta:
                    return {
                        "paper_id": first_meta.get("paper_id"),
                        "file_name": first_meta.get("file_name"),
                        "title": first_meta.get("title"),
                        "file_hash": file_hash,
                        "chunk_count": matched_count,
                        "user_id": first_meta.get("user_id"),
                    }
        except Exception:
            pass
        return None

    def count_chunks(self) -> int:
        if self._is_lightweight:
            return self._fallback.count_chunks()
        try:
            return self.collection.count()
        except Exception:
            return 0
