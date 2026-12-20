from typing import Dict, Any, Optional
try:
    import pypdf as PyPDF2
except ImportError:
    import PyPDF2
import hashlib
import os
import re
from pathlib import Path
from datetime import datetime, timezone
from ..core.config import Config
from ..security.security_config import security_config
from ..security.prompt_injection import prompt_injection_detector


def _sanitize_meta_text(val: Any, default: str = "") -> str:
    if not val:
        return default
    s = re.sub(r"[\x00-\x1f\x7f<>]", " ", str(val)).strip()
    # Neutralize any embedded prompt injection in PDF metadata tags
    res = prompt_injection_detector.sanitize_untrusted_content(s, source_label="pdf_metadata")
    return res.sanitized_text[:200] or default


class DocumentLoader:
    """Load and process PDF documents safely with integrity & page bounds."""

    def __init__(self):
        self.upload_dir = Config.UPLOAD_DIR
        Path(self.upload_dir).mkdir(parents=True, exist_ok=True)
        self._metadata_cache = {}

    def load_pdf(
        self,
        file_path: str,
        original_filename: Optional[str] = None,
        user_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Load a PDF and extract text and sanitized provenance metadata."""
        try:
            with open(file_path, "rb") as f:
                raw_bytes = f.read()

            file_hash = hashlib.sha256(raw_bytes).hexdigest()

            with open(file_path, "rb") as f:
                reader = PyPDF2.PdfReader(f, strict=False)
                if getattr(reader, "is_encrypted", False):
                    raise ValueError("Encrypted or password-protected PDFs are not supported.")

                num_pages = len(reader.pages)
                if num_pages > security_config.MAX_PDF_PAGES:
                    raise ValueError(
                        f"PDF exceeds maximum allowed page count ({num_pages} > {security_config.MAX_PDF_PAGES})."
                    )

                metadata = reader.metadata or {}

                pages = []
                for i, page in enumerate(reader.pages):
                    text = page.extract_text() or ""
                    if text.strip():
                        pages.append(
                            {
                                "page_number": i + 1,
                                "content": text,
                                "metadata": {"page": i + 1},
                            }
                        )

            file_name = os.path.basename((original_filename or file_path).replace("\\", "/"))
            paper_id = self._generate_paper_id(file_name)
            fallback_title = os.path.splitext(file_name)[0]
            clean_title = _sanitize_meta_text(metadata.get("/Title"), fallback_title)
            if clean_title.lower() in ("untitled", "document", ""):
                clean_title = fallback_title
            clean_authors = _sanitize_meta_text(metadata.get("/Author"), "")
            clean_year = _sanitize_meta_text(metadata.get("/CreationDate"), "")
            combined_sample = "\n".join(p["content"] for p in pages[:3]).lower()
            is_synthetic = bool(
                re.search(
                    r"\b(synthetic\s+(?:benchmark|research\s+paper|study|dataset|data)|fictional\s+(?:university|dining|institution|authors?)|simulated\s+study|all\s+data\s+are\s+synthetic)\b",
                    combined_sample,
                )
            )

            return {
                "paper_id": paper_id,
                "file_name": file_name,
                "original_filename": file_name,
                "file_path": file_path,
                "file_hash": file_hash,
                "user_id": user_id or "guest",
                "owner_id": user_id or "guest",
                "title": clean_title,
                "authors": clean_authors,
                "year": clean_year,
                "pages": pages,
                "total_pages": max(num_pages, len(pages)),
                "is_synthetic_study": is_synthetic,
                "processed_at": datetime.now(timezone.utc).isoformat(),
                "upload_timestamp": datetime.now(timezone.utc).isoformat(),
                "document_status": "verified",
            }
        except Exception as e:
            raise Exception(f"Failed to load PDF {os.path.basename(file_path)}: {str(e)}")

    def _generate_paper_id(self, file_name: str) -> str:
        """Generate a stable paper ID."""
        base = re.sub(r"\.pdf$", "", file_name, flags=re.IGNORECASE).lower()
        base = "".join(c for c in base if c.isalnum() or c == "_")
        return base[:100] or "paper"

    def get_file_hash(self, file_path: str) -> str:
        """Compute SHA-256 file hash for integrity and duplicate detection."""
        with open(file_path, "rb") as f:
            return hashlib.sha256(f.read()).hexdigest()
