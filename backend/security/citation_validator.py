"""Citation verification, page-range checking, and evidence tiering (Module G)."""

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set

from .audit_logger import audit_logger
from .security_config import security_config


_PAGE_REF_RE = re.compile(r"\[?\bPages?\s*(\d{1,4})(?:\s*[-,]\s*(\d{1,4}))?\]?", re.IGNORECASE)


@dataclass
class CitationValidationReport:
    valid: bool
    cited_pages: List[int] = field(default_factory=list)
    invalid_pages: List[int] = field(default_factory=list)
    grounded_ratio: float = 1.0
    evidence_tier: str = "evidence_backed"  # evidence_backed | reasonable_interpretation | speculative_hypothesis
    warnings: List[str] = field(default_factory=list)


class CitationValidator:
    """Validates cited page numbers and quote grounding against retrieved source chunks."""

    def extract_cited_pages(self, text: str) -> List[int]:
        pages: Set[int] = set()
        if not text:
            return []
        for match in _PAGE_REF_RE.finditer(text):
            try:
                p1 = int(match.group(1))
                if p1 > 0:
                    pages.add(p1)
                if match.group(2):
                    p2 = int(match.group(2))
                    if p2 > 0:
                        pages.add(p2)
            except ValueError:
                continue
        return sorted(pages)

    def validate_citations(
        self,
        response_text: str,
        source_chunks: List[Dict[str, Any]],
        total_pages: Optional[int] = None,
        source_layer: str = "explicit",
        user_id: Optional[str] = None,
    ) -> CitationValidationReport:
        """
        Check page citations against known paper page bounds and retrieved chunks.
        Never silently strips creative/speculative ideas; labels evidence tiers transparently.
        """
        cited_pages = self.extract_cited_pages(response_text)
        chunk_pages: Set[int] = set()
        max_known_page = total_pages or 0

        for ch in source_chunks:
            meta = ch.get("metadata") or {}
            try:
                p = int(meta.get("page_number", 0) or 0)
                if p > 0:
                    chunk_pages.add(p)
                tp = int(meta.get("total_pages", 0) or 0)
                if tp > max_known_page:
                    max_known_page = tp
            except (TypeError, ValueError):
                continue

        if max_known_page <= 0 and chunk_pages:
            max_known_page = max(chunk_pages)

        invalid_pages: List[int] = []
        warnings: List[str] = []

        for page in cited_pages:
            if max_known_page > 0 and page > max_known_page:
                invalid_pages.append(page)
            elif page <= 0:
                invalid_pages.append(page)

        if invalid_pages:
            warnings.append(
                f"Detected out-of-range page citations {invalid_pages} (paper length: {max_known_page or 'unknown'} pages)."
            )
            audit_logger.log_event(
                event_type="invalid_citation_detected",
                outcome="flagged",
                severity="medium",
                user_id=user_id,
                details={
                    "invalid_pages": invalid_pages,
                    "max_known_page": max_known_page,
                },
            )

        # Check lexical grounding overlap between answer & retrieved chunk text
        grounded_ratio = self._compute_lexical_grounding(response_text, source_chunks)

        # Distinguish evidence tiers clearly
        if source_layer == "explicit" and grounded_ratio >= 0.25 and not invalid_pages:
            tier = "evidence_backed"
        elif source_layer in ("inferred", "external") or (grounded_ratio >= 0.12 and not invalid_pages):
            tier = "reasonable_interpretation"
        else:
            tier = "speculative_hypothesis"

        is_valid = len(invalid_pages) == 0
        if security_config.REQUIRE_CITATIONS and source_layer == "explicit" and not source_chunks:
            is_valid = False
            warnings.append("Insufficient retrieved paper passages for grounded answer.")

        return CitationValidationReport(
            valid=is_valid,
            cited_pages=cited_pages,
            invalid_pages=invalid_pages,
            grounded_ratio=round(grounded_ratio, 3),
            evidence_tier=tier,
            warnings=warnings,
        )

    @staticmethod
    def _compute_lexical_grounding(response_text: str, source_chunks: List[Dict[str, Any]]) -> float:
        if not response_text or not source_chunks:
            return 0.0
        chunk_corpus = " ".join(str(c.get("text", "")).lower() for c in source_chunks)
        chunk_words = set(re.findall(r"\b[a-z]{4,}\b", chunk_corpus))
        if not chunk_words:
            return 0.0
        resp_words = set(re.findall(r"\b[a-z]{4,}\b", response_text.lower()))
        stopwords = {"that", "this", "with", "from", "they", "their", "have", "were", "which", "these", "those", "such", "more", "also", "been", "into", "about"}
        meaningful_resp = resp_words - stopwords
        if not meaningful_resp:
            return 0.0
        overlap = meaningful_resp & chunk_words
        return min(1.0, len(overlap) / max(1, len(meaningful_resp)))

    @staticmethod
    def sanitize_out_of_range_pages(response_text: str, invalid_pages: List[int]) -> str:
        """Annotate unverifiable page numbers so hallucinated page refs do not mislead users."""
        if not invalid_pages or not response_text:
            return response_text
        patched = response_text
        for p in invalid_pages:
            patched = re.sub(
                rf"\[?\bPages?\s*{p}\b\]?",
                f"[Page {p} - unverified page reference]",
                patched,
                flags=re.IGNORECASE,
            )
        return patched


citation_validator = CitationValidator()
