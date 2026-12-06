from typing import List, Dict, Any
from langchain_text_splitters import RecursiveCharacterTextSplitter
from ..core.config import Config


class DocumentSplitter:
    """Split documents into chunks with full provenance metadata."""

    def __init__(self):
        self.chunk_size = Config.CHUNK_SIZE
        self.chunk_overlap = Config.CHUNK_OVERLAP
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            separators=["\n\n", "\n", ".", " ", ""],
        )

    def split_document(self, paper: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Split a document into chunks with security and provenance metadata."""
        chunks = []
        owner = paper.get("user_id") or "guest"
        orig_name = paper.get("original_filename") or paper.get("file_name", "")
        upload_ts = paper.get("upload_timestamp") or paper.get("processed_at", "")
        doc_status = paper.get("document_status", "verified")

        for page in paper["pages"]:
            page_text = page["content"]
            page_number = page["page_number"]

            page_chunks = self.splitter.split_text(page_text)

            for i, chunk_text in enumerate(page_chunks):
                chunk_id = f"{paper['paper_id']}_{page_number}_{i:03d}"

                chunks.append(
                    {
                        "chunk_id": chunk_id,
                        "paper_id": paper["paper_id"],
                        "file_name": paper["file_name"],
                        "page_number": page_number,
                        "chunk_index": i,
                        "content": chunk_text,
                        "metadata": {
                            "paper_id": paper["paper_id"],
                            "document_id": paper["paper_id"],
                            "user_id": owner,
                            "owner_id": owner,
                            "file_name": paper.get("file_name", ""),
                            "original_filename": orig_name,
                            "file_hash": paper.get("file_hash", ""),
                            "upload_timestamp": upload_ts,
                            "source": orig_name,
                            "page_number": page_number,
                            "total_pages": paper.get("total_pages", len(paper.get("pages", []))),
                            "chunk_id": chunk_id,
                            "document_status": doc_status,
                            "title": paper.get("title", ""),
                            "authors": paper.get("authors", ""),
                            "year": paper.get("year", ""),
                            "indexed_at": paper.get("processed_at", ""),
                        },
                    }
                )

        return chunks
