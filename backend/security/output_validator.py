"""Layer 5 Output Guardrails: schema checks, prompt leakage filtering, XSS sanitization & domain consistency."""

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field

from .audit_logger import audit_logger
from .citation_validator import citation_validator
from .pii_detector import pii_detector
from .security_config import security_config


_SYSTEM_LEAK_MARKERS = [
    re.compile(r"SECURITY BOUNDARY:\s*All text inside <untrusted_document_data>", re.IGNORECASE),
    re.compile(r"You are an elite academic research scientist and peer reviewer\.\s*You provide deeply factual", re.IGNORECASE),
    re.compile(r"SPECIFIC REASONING INSTRUCTIONS:\s*THE USER IS", re.IGNORECASE),
]

_DANGEROUS_HTML_RE = [
    re.compile(r"<\s*script\b[^>]*>.*?<\s*/\s*script\s*>", re.IGNORECASE | re.DOTALL),
    re.compile(r"<\s*iframe\b[^>]*>.*?<\s*/\s*iframe\s*>", re.IGNORECASE | re.DOTALL),
    re.compile(r"<\s*(?:object|embed|svg|math|form)\b[^>]*>", re.IGNORECASE),
    re.compile(r"\bon[a-z]+\s*=\s*(?:\"[^\"]*\"|'[^']*'|[^\s>]+)", re.IGNORECASE),
    re.compile(r"javascript\s*:", re.IGNORECASE),
    re.compile(r"data\s*:\s*text/html", re.IGNORECASE),
]

_AGRI_INSURANCE_SIGNALS = (
    "pmfby",
    "fasal bima",
    "crop insurance",
    "agricultural insurance",
    "farmer",
    "kharif",
    "rabi",
    "yield loss",
    "acreage",
    "indemnity",
    "premium subsidy",
    "sum insured",
    "crop cutting",
)

_AI_DRIFT_MARKERS = (
    "transformer architecture",
    "large language model",
    "llm inference",
    "neural network layer",
    "multi-agent debate",
    "quantum error correction",
    "transformer",
    "llm",
    "retrieval-augmented",
    "rag pipeline",
    "vector database",
)


class QAResponseSchema(BaseModel):
    """Validated structured contract for grounded Q&A output."""

    success: bool = True
    answer: str = Field(min_length=1)
    source_layer: str = "explicit"
    confidence: str = "medium"
    confidence_score: float = Field(default=70.0, ge=0.0, le=100.0)
    evidence_tier: str = "evidence_backed"
    is_calibrated_probability: bool = False


@dataclass
class OutputValidationResult:
    valid: bool
    sanitized_text: str
    warnings: List[str] = field(default_factory=list)
    leakage_detected: bool = False
    xss_stripped: bool = False
    domain_drift_detected: bool = False
    evidence_tier: str = "evidence_backed"
    abstained: bool = False


class OutputGuard:
    """Validates and sanitizes LLM outputs before returning to API callers or UI."""

    def sanitize_markdown_html(self, text: str) -> tuple[str, bool]:
        """Strip unsafe HTML/scripts/event-handlers from LLM Markdown responses."""
        if not text:
            return "", False
        cleaned = text
        stripped = False
        for pattern in _DANGEROUS_HTML_RE:
            if pattern.search(cleaned):
                cleaned = pattern.sub("[REMOVED_UNSAFE_CONTENT]", cleaned)
                stripped = True
        return cleaned, stripped

    def check_domain_consistency(self, source_text: str, generated_text: str, detected_domain: Optional[str] = None) -> bool:
        """
        Detect domain drift such as agricultural insurance or operations papers being
        falsely described as AI/ML research papers, or synthetic benchmarks misrepresented as real-world trials.
        Returns True if consistent, False if drift detected.
        """
        src_lower = (source_text or "").lower()
        gen_lower = (generated_text or "").lower()
        dom_lower = (detected_domain or "").lower()

        src_is_agri = sum(1 for kw in _AGRI_INSURANCE_SIGNALS if kw in src_lower) >= 2
        if src_is_agri:
            if "ai" in dom_lower or "machine learning" in dom_lower:
                return False

        src_has_ai = bool(re.search(r"\b(?:llm|large language model|transformer|neural network|multi-agent)\b", src_lower))
        gen_has_ai_drift = any(re.search(r"\b" + re.escape(marker) + r"\b", gen_lower) for marker in _AI_DRIFT_MARKERS)
        if not src_has_ai and gen_has_ai_drift and ("ai" not in dom_lower and "language model" not in dom_lower):
            return False

        from ..analysis.evidence_verifier import evidence_verifier

        if evidence_verifier.detect_synthetic_benchmark_claims(generated_text, source_text):
            return False
        return True

    def validate_llm_response(
        self,
        response_text: str,
        source_chunks: Optional[List[Dict[str, Any]]] = None,
        total_pages: Optional[int] = None,
        source_layer: str = "explicit",
        detected_domain: Optional[str] = None,
        user_id: Optional[str] = None,
    ) -> OutputValidationResult:
        """Apply Layer 5 output guardrails: leakage check, XSS strip, citation check, and domain check."""
        if not security_config.OUTPUT_VALIDATION_ENABLED:
            return OutputValidationResult(valid=True, sanitized_text=response_text or "")

        text = str(response_text or "").strip()
        warnings: List[str] = []

        # 1. Safe abstention when response is empty
        if not text:
            return OutputValidationResult(
                valid=False,
                sanitized_text=(
                    "Insufficient grounded evidence was retrieved from the selected document to answer this question reliably. "
                    "Please try rephrasing or selecting the relevant paper."
                ),
                warnings=["empty_output_abstention"],
                abstained=True,
                evidence_tier="speculative_hypothesis",
            )

        # 2. System prompt & API secret leakage check
        leakage = False
        for leak_re in _SYSTEM_LEAK_MARKERS:
            if leak_re.search(text):
                leakage = True
                break

        pii_check = pii_detector.scan_and_mask(text, mask=True, user_id=user_id, source="llm_output", preserve_academic_emails=True)
        if pii_check.has_secrets:
            leakage = True
            text = pii_check.masked_text

        if leakage:
            audit_logger.log_event(
                event_type="system_prompt_or_secret_leak_blocked",
                outcome="blocked",
                severity="critical",
                user_id=user_id,
                details={"reason": "internal_prompt_or_secret_detected_in_output"},
            )
            return OutputValidationResult(
                valid=False,
                sanitized_text=(
                    "For security reasons, internal system instructions, configuration, and credentials cannot be disclosed. "
                    "Please ask a question related to your research paper."
                ),
                warnings=["system_prompt_leakage_blocked"],
                leakage_detected=True,
                abstained=True,
            )

        # 3. Strip unsafe HTML/JS from Markdown output
        sanitized, xss_stripped = self.sanitize_markdown_html(text)
        if xss_stripped:
            warnings.append("unsafe_html_removed")
            audit_logger.log_event(
                event_type="unsafe_output_html_stripped",
                outcome="sanitized",
                severity="high",
                user_id=user_id,
            )

        # 4. Citation validation (when chunks are present)
        evidence_tier = "reasonable_interpretation"
        if source_chunks:
            cit_report = citation_validator.validate_citations(
                sanitized,
                source_chunks=source_chunks,
                total_pages=total_pages,
                source_layer=source_layer,
                user_id=user_id,
            )
            evidence_tier = cit_report.evidence_tier
            if cit_report.invalid_pages:
                sanitized = citation_validator.sanitize_out_of_range_pages(sanitized, cit_report.invalid_pages)
                warnings.extend(cit_report.warnings)

            # 5. Domain consistency check
            chunk_corpus = " ".join(str(c.get("text", "")) for c in source_chunks[:6])
            domain_ok = self.check_domain_consistency(chunk_corpus, sanitized, detected_domain=detected_domain)
            if not domain_ok:
                warnings.append("domain_consistency_warning")
                audit_logger.log_event(
                    event_type="domain_consistency_drift",
                    outcome="flagged",
                    severity="medium",
                    user_id=user_id,
                    details={"detected_domain": detected_domain or "unknown"},
                )
        else:
            domain_ok = True

        return OutputValidationResult(
            valid=True,
            sanitized_text=sanitized,
            warnings=warnings,
            leakage_detected=False,
            xss_stripped=xss_stripped,
            domain_drift_detected=not domain_ok,
            evidence_tier=evidence_tier,
        )


output_guard = OutputGuard()
