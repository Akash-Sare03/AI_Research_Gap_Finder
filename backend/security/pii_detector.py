"""PII and secret detection & optional masking (pure-Python + optional Microsoft Presidio)."""

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from .audit_logger import audit_logger
from .security_config import security_config


def _luhn_valid(number_str: str) -> bool:
    digits = [int(d) for d in re.sub(r"\D", "", number_str)]
    if len(digits) < 13 or len(digits) > 19:
        return False
    checksum = 0
    reverse_digits = digits[::-1]
    for idx, d in enumerate(reverse_digits):
        if idx % 2 == 1:
            d *= 2
            if d > 9:
                d -= 9
        checksum += d
    return checksum % 10 == 0


_PII_PATTERNS: List[Tuple[str, re.Pattern, str]] = [
    ("GROQ_API_KEY", re.compile(r"\bgsk_[A-Za-z0-9]{16,}\b"), "[REDACTED_GROQ_KEY]"),
    ("OPENAI_API_KEY", re.compile(r"\bsk-(?:proj-)?[A-Za-z0-9_-]{20,}\b"), "[REDACTED_API_KEY]"),
    ("TAVILY_API_KEY", re.compile(r"\btvly-[A-Za-z0-9_-]{12,}\b"), "[REDACTED_TAVILY_KEY]"),
    ("AWS_ACCESS_KEY", re.compile(r"\bAKIA[0-9A-Z]{16}\b"), "[REDACTED_AWS_KEY]"),
    ("PRIVATE_KEY_BLOCK", re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----"), "[REDACTED_PRIVATE_KEY]"),
    ("JWT_TOKEN", re.compile(r"\beyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b"), "[REDACTED_JWT]"),
    ("SSN", re.compile(r"\b(?!000|666|9\d\d)\d{3}-(?!00)\d{2}-(?!0000)\d{4}\b"), "[REDACTED_SSN]"),
    ("EMAIL", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"), "[REDACTED_EMAIL]"),
    (
        "PHONE",
        re.compile(r"(?<!\w)(?:\+?\d{1,3}[\s.-]?)?\(?\d{3}\)?[\s.-]\d{3}[\s.-]\d{4}(?!\w)"),
        "[REDACTED_PHONE]",
    ),
    ("CREDIT_CARD", re.compile(r"\b(?:\d[ -]*?){13,19}\b"), "[REDACTED_CARD]"),
]


@dataclass
class PIIScanResult:
    has_pii: bool
    has_secrets: bool
    findings: List[Dict[str, Any]] = field(default_factory=list)
    masked_text: str = ""
    engine: str = "regex_luhn"


class PIIDetector:
    """Fast PII and credential detector with optional Microsoft Presidio backend."""

    def __init__(self):
        self._presidio_analyzer = None
        self._presidio_checked = False

    def _try_load_presidio(self):
        if self._presidio_checked:
            return self._presidio_analyzer
        self._presidio_checked = True
        try:
            from presidio_analyzer import AnalyzerEngine  # type: ignore

            self._presidio_analyzer = AnalyzerEngine()
        except Exception:
            self._presidio_analyzer = None
        return self._presidio_analyzer

    def scan_and_mask(
        self,
        text: str,
        mask: Optional[bool] = None,
        user_id: Optional[str] = None,
        source: str = "input",
        preserve_academic_emails: bool = False,
    ) -> PIIScanResult:
        """Detect PII/secrets in text and optionally mask before external LLM calls."""
        if not text:
            return PIIScanResult(has_pii=False, has_secrets=False, masked_text="")

        if not security_config.PII_DETECTION_ENABLED:
            return PIIScanResult(has_pii=False, has_secrets=False, masked_text=text, engine="disabled")

        do_mask = security_config.PII_MASKING_ENABLED if mask is None else mask
        findings: List[Dict[str, Any]] = []
        masked = text
        has_secrets = False

        for label, pattern, replacement in _PII_PATTERNS:
            matches = list(pattern.finditer(masked))
            if not matches:
                continue

            valid_spans: List[Tuple[int, int]] = []
            for m in matches:
                matched_val = m.group(0)
                if label == "CREDIT_CARD" and not _luhn_valid(matched_val):
                    continue
                if label == "EMAIL" and preserve_academic_emails:
                    continue
                valid_spans.append((m.start(), m.end()))
                if label in (
                    "GROQ_API_KEY",
                    "OPENAI_API_KEY",
                    "TAVILY_API_KEY",
                    "AWS_ACCESS_KEY",
                    "PRIVATE_KEY_BLOCK",
                    "JWT_TOKEN",
                ):
                    has_secrets = True
                findings.append(
                    {
                        "entity_type": label,
                        "start": m.start(),
                        "end": m.end(),
                        "source": source,
                    }
                )

            if do_mask and valid_spans:
                # Replace right-to-left to preserve offsets
                for start, end in reversed(valid_spans):
                    masked = masked[:start] + replacement + masked[end:]

        # Optional Microsoft Presidio check only when installed locally
        engine = "regex_luhn"
        analyzer = self._try_load_presidio()
        if analyzer is not None and len(text) <= 8000:
            try:
                presidio_res = analyzer.analyze(
                    text=masked if do_mask else text,
                    entities=["PHONE_NUMBER", "US_SSN", "CREDIT_CARD", "IP_ADDRESS"],
                    language="en",
                )
                for r in presidio_res:
                    if r.score >= 0.75:
                        findings.append(
                            {
                                "entity_type": f"PRESIDIO_{r.entity_type}",
                                "start": r.start,
                                "end": r.end,
                                "score": round(r.score, 2),
                                "source": source,
                            }
                        )
                engine = "regex_luhn+presidio"
            except Exception:
                pass

        has_pii = len(findings) > 0
        if has_pii:
            entity_types = sorted({f["entity_type"] for f in findings})
            audit_logger.log_event(
                event_type="pii_detected",
                outcome="masked" if do_mask else "flagged",
                severity="high" if has_secrets else "medium",
                user_id=user_id,
                details={
                    "source": source,
                    "entity_types": entity_types,
                    "count": len(findings),
                },
            )

        return PIIScanResult(
            has_pii=has_pii,
            has_secrets=has_secrets,
            findings=findings,
            masked_text=masked if do_mask else text,
            engine=engine,
        )


pii_detector = PIIDetector()
