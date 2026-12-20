"""Layer 2 Retrieval Guardrails: document ownership, metadata validation, chunk sanitization & context caps."""

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from .audit_logger import audit_logger
from .pii_detector import pii_detector
from .prompt_injection import prompt_injection_detector
from .security_config import security_config


_LEGACY_PUBLIC_OWNERS = {"guest", "global", "default_user", ""}


@dataclass
class RetrievalValidationResult:
    authorized_chunks: List[Dict[str, Any]]
    denied_count: int = 0
    flagged_injection_count: int = 0
    total_chars: int = 0
    warnings: List[str] = field(default_factory=list)


class RetrievalGuard:
    """Enforces user-scoped authorization, indirect injection filtering, and context caps on RAG chunks."""

    @staticmethod
    def normalize_user_scope(user_id: Optional[str]) -> str:
        clean = (user_id or "").strip().lower()
        if not clean or clean in ("guest", "anonymous"):
            return "guest"
        return clean

    @classmethod
    def is_owner_authorized(cls, chunk_owner: Optional[str], requesting_user: Optional[str]) -> bool:
        """
        Strict ownership check:
        - Authenticated user: matches ONLY their exact user_id.
        - Guest user: matches ONLY guest/global/legacy public documents.
        """
        req_scope = cls.normalize_user_scope(requesting_user)
        owner_clean = (chunk_owner or "").strip().lower()

        if req_scope != "guest":
            return owner_clean == req_scope
        return owner_clean in _LEGACY_PUBLIC_OWNERS

    @classmethod
    def build_user_cache_scope(cls, user_id: Optional[str]) -> str:
        scope = cls.normalize_user_scope(user_id)
        return re.sub(r"[^a-zA-Z0-9_-]", "_", scope)

    def authorize_paper_chunks(
        self,
        chunks: List[Dict[str, Any]],
        user_id: Optional[str],
        paper_id: Optional[str] = None,
        mask_pii: bool = False,
        max_chunks_override: Optional[int] = None,
        max_chars_override: Optional[int] = None,
    ) -> RetrievalValidationResult:
        """Filter chunks by ownership, sanitize indirect injections, and enforce context limits."""
        authorized: List[Dict[str, Any]] = []
        denied = 0
        flagged_inj = 0
        warnings: List[str] = []

        max_chunks = max_chunks_override if max_chunks_override is not None else security_config.MAX_CHUNKS_PER_QUERY
        max_chars = max_chars_override if max_chars_override is not None else (security_config.MAX_CONTEXT_TOKENS * 4)
        total_chars = 0

        for chunk in chunks:
            meta = chunk.get("metadata") or {}
            owner = meta.get("user_id")
            if not self.is_owner_authorized(owner, user_id):
                denied += 1
                continue

            # Validate required provenance metadata
            text = str(chunk.get("text") or chunk.get("document") or "")
            if not text.strip():
                continue

            # Screen & sanitize indirect prompt injection payloads inside document chunks
            inj = prompt_injection_detector.sanitize_untrusted_content(
                text,
                source_label=f"chunk:{meta.get('paper_id', paper_id or 'unknown')}:p{meta.get('page_number', '?')}",
                user_id=user_id,
            )
            clean_text = inj.sanitized_text
            if inj.is_suspicious:
                flagged_inj += 1
                warnings.append(f"neutralized_indirect_injection_p{meta.get('page_number', '?')}")

            if mask_pii:
                pii_res = pii_detector.scan_and_mask(clean_text, user_id=user_id, source="rag_chunk")
                clean_text = pii_res.masked_text

            if len(authorized) >= max_chunks or (total_chars + len(clean_text) > max_chars and authorized):
                break

            sanitized_chunk = dict(chunk)
            sanitized_chunk["text"] = clean_text
            sanitized_chunk["metadata"] = {
                **meta,
                "paper_id": meta.get("paper_id", paper_id or "unknown"),
                "page_number": meta.get("page_number", 1),
                "document_status": meta.get("document_status", "verified"),
            }
            authorized.append(sanitized_chunk)
            total_chars += len(clean_text)

        if denied > 0:
            audit_logger.log_event(
                event_type="retrieval_access_denied",
                outcome="blocked",
                severity="high",
                user_id=user_id,
                details={
                    "paper_id": paper_id,
                    "denied_chunks": denied,
                    "authorized_chunks": len(authorized),
                },
            )

        return RetrievalValidationResult(
            authorized_chunks=authorized,
            denied_count=denied,
            flagged_injection_count=flagged_inj,
            total_chars=total_chars,
            warnings=warnings,
        )

    @staticmethod
    def validate_external_url(url: Optional[str]) -> bool:
        """Outbound domain/scheme allowlist verification for external research sources."""
        if not url or not isinstance(url, str):
            return False
        u = url.strip()
        if not (u.startswith("https://") or u.startswith("http://")):
            return False
        match = re.match(r"^https?://([^/:?#]+)", u, re.IGNORECASE)
        if not match:
            return False
        host = match.group(1).lower()
        return any(host == dom or host.endswith("." + dom) for dom in security_config.ALLOWED_EXTERNAL_DOMAINS)


retrieval_guard = RetrievalGuard()
