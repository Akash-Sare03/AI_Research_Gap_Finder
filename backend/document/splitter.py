import re
from typing import List, Dict, Any, Tuple, Optional
from ..core.config import Config


_NUMBERED_SECTION_RE = re.compile(
    r"^(?:(\d+(?:\.\d+)*)\.?\s+[A-Z][^\n]{2,90}|Appendix\s+[A-Z0-9]+\.?\s+[^\n]{2,80}|Abstract|Introduction|Methodology|Methods|Results|Discussion|Conclusion|Conclusions|References|Limitations|Ethics|Future research directions|Research questions)\s*$",
    re.IGNORECASE,
)

_TABLE_HEADER_RE = re.compile(
    r"^(?:Table\s+\d+|Hall\s+Service-days|Forecast model\s+Test|Condition\s+Hall-days|Day group\s+U surplus|Menu category\s+Test|Model variant\s+Test|Field\s+Meaning\s+Notes)\b",
    re.IGNORECASE,
)

_TABLE_REF_RE = re.compile(r"\b((?:Table|Figure|Fig\.|Appendix)\s+[A-Z0-9]+(?:\.\d+)?)\b", re.IGNORECASE)


def _is_tabular_line(line: str) -> bool:
    s = line.strip()
    if not s or len(s) > 220:
        return False
    if "|" in s and s.count("|") >= 2:
        return True
    if _TABLE_HEADER_RE.match(s):
        return True
    num_tokens = re.findall(r"[-+]?\d+(?:\.\d+)?%?", s)
    # Multi-column numeric or structured short label-value rows typical of extracted PDF tables
    if len(num_tokens) >= 2 and len(s.split()) <= 18 and not s.endswith("."):
        return True
    return False


def _detect_equation_line(line: str) -> bool:
    s = line.strip()
    if not s:
        return False
    return bool(re.search(r"(?:MAE|WAPE|RMSE|MSE|Surplus rate|Relative .* reduction)\s*=|Σ|∑|\\frac|\\sum", s))


class DocumentSplitter:
    """Split documents into section-aware, table-preserving chunks with full provenance metadata."""

    def __init__(self, chunk_size: Optional[int] = None, chunk_overlap: Optional[int] = None):
        self.chunk_size = chunk_size or Config.CHUNK_SIZE
        self.chunk_overlap = chunk_overlap if chunk_overlap is not None else Config.CHUNK_OVERLAP
        self._splitter = None

    @property
    def splitter(self):
        if self._splitter is None:
            from langchain_text_splitters import RecursiveCharacterTextSplitter
            self._splitter = RecursiveCharacterTextSplitter(
                chunk_size=self.chunk_size,
                chunk_overlap=self.chunk_overlap,
                separators=["\n\n", "\n", ".", " ", ""],
            )
        return self._splitter

    def _segment_page(self, page_text: str, active_section: str) -> Tuple[List[Dict[str, Any]], str]:
        """Group contiguous table rows cleanly while tracking active section headings."""
        lines = (page_text or "").splitlines()
        segments: List[Dict[str, Any]] = []
        prose_buf: List[str] = []
        table_buf: List[str] = []
        current_section = active_section

        def flush_prose():
            nonlocal prose_buf
            txt = "\n".join(prose_buf).strip()
            prose_buf = []
            if txt:
                chunk_type = "appendix" if current_section.lower().startswith("appendix") else "text"
                if _detect_equation_line(txt) and len(txt) < 400:
                    chunk_type = "equation"
                segments.append({"text": txt, "section": current_section, "chunk_type": chunk_type})

        def flush_table():
            nonlocal table_buf
            txt = "\n".join(table_buf).strip()
            table_buf = []
            if txt:
                segments.append({"text": txt, "section": current_section, "chunk_type": "table"})

        for raw_line in lines:
            line = raw_line.strip()
            if not line:
                if table_buf:
                    flush_table()
                elif prose_buf:
                    prose_buf.append("")
                continue

            if _NUMBERED_SECTION_RE.match(line) and not _is_tabular_line(line):
                flush_table()
                flush_prose()
                current_section = line[:120]
                prose_buf.append(line)
                continue

            if _is_tabular_line(line):
                flush_prose()
                table_buf.append(line)
                if sum(len(x) for x in table_buf) >= 1200:
                    flush_table()
                continue

            # Regular prose line: flush table buffer if one was active (unless it's a single-line continuation note? flush cleanly)
            if table_buf:
                flush_table()
            prose_buf.append(line)

        flush_table()
        flush_prose()
        return segments, current_section

    def split_document(self, paper: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Split a document into section-tagged, table-aware chunks with provenance metadata."""
        chunks: List[Dict[str, Any]] = []
        owner = paper.get("user_id") or "guest"
        orig_name = paper.get("original_filename") or paper.get("file_name", "")
        upload_ts = paper.get("upload_timestamp") or paper.get("processed_at", "")
        doc_status = paper.get("document_status", "verified")
        is_synthetic = bool(paper.get("is_synthetic_study", False))
        active_section = "Title & Abstract"

        if not is_synthetic and paper.get("pages"):
            sample_head = "\n".join(str(p.get("content", "")) for p in paper["pages"][:2]).lower()
            is_synthetic = bool(
                re.search(
                    r"\b(synthetic\s+(?:benchmark|research\s+paper|study|dataset|data)|fictional\s+(?:university|dining|institution)|all\s+data\s+are\s+synthetic)\b",
                    sample_head,
                )
            )

        for page in paper["pages"]:
            page_text = page["content"]
            page_number = page["page_number"]
            segments, active_section = self._segment_page(page_text, active_section)

            page_chunk_idx = 0
            for seg in segments:
                seg_text = seg["text"]
                seg_section = seg["section"]
                seg_type = seg["chunk_type"]

                if seg_type == "table" and len(seg_text) <= max(self.chunk_size * 3, 1500):
                    sub_chunks = [seg_text]
                else:
                    sub_chunks = self.splitter.split_text(seg_text)

                for chunk_text in sub_chunks:
                    if not chunk_text.strip():
                        continue
                    chunk_id = f"{paper['paper_id']}_{page_number}_{page_chunk_idx:03d}"
                    page_chunk_idx += 1

                    table_refs = ", ".join(sorted(set(m.group(1) for m in _TABLE_REF_RE.finditer(chunk_text))))
                    has_numbers = bool(re.search(r"\d+(?:\.\d+)?", chunk_text))

                    chunks.append(
                        {
                            "chunk_id": chunk_id,
                            "paper_id": paper["paper_id"],
                            "file_name": paper["file_name"],
                            "page_number": page_number,
                            "chunk_index": page_chunk_idx - 1,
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
                                "section_heading": seg_section,
                                "chunk_type": seg_type,
                                "table_or_figure": table_refs,
                                "has_numbers": has_numbers,
                                "is_synthetic_study": is_synthetic,
                            },
                        }
                    )

        return chunks
