"""Layer 1 Input Guardrails: input validation, length enforcement, injection & PII screening."""

import re
from dataclasses import dataclass, field
from typing import List, Optional

from .audit_logger import audit_logger
from .pii_detector import pii_detector
from .prompt_injection import prompt_injection_detector
from .security_config import security_config


_CONTROL_CHAR_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


@dataclass
class InputGuardResult:
    allowed: bool
    sanitized_text: str
    block_reason: str = ""
    warnings: List[str] = field(default_factory=list)
    injection_risk: float = 0.0
    pii_detected: bool = False


class InputGuard:
    """Validates and sanitizes user inputs before entering RAG or multi-agent pipelines."""

    def validate_query(
        self,
        text: str,
        user_id: Optional[str] = None,
        request_id: Optional[str] = None,
        field_name: str = "query",
    ) -> InputGuardResult:
        if text is None or not isinstance(text, str):
            return InputGuardResult(allowed=False, sanitized_text="", block_reason=f"{field_name} must be a non-empty string.")

        cleaned = _CONTROL_CHAR_RE.sub("", text).strip()
        if not cleaned:
            return InputGuardResult(allowed=False, sanitized_text="", block_reason=f"{field_name} cannot be empty.")

        max_chars = security_config.MAX_INPUT_CHARS
        if len(cleaned) > max_chars:
            audit_logger.log_event(
                event_type="input_length_exceeded",
                outcome="blocked",
                severity="medium",
                user_id=user_id,
                request_id=request_id,
                details={"field": field_name, "length": len(cleaned), "limit": max_chars},
            )
            return InputGuardResult(
                allowed=False,
                sanitized_text="",
                block_reason=f"Input exceeds maximum allowed length of {max_chars} characters.",
            )

        warnings: List[str] = []

        # 1. Direct prompt injection / jailbreak check
        inj = prompt_injection_detector.inspect_direct_input(cleaned, user_id=user_id, request_id=request_id)
        if inj.should_block:
            return InputGuardResult(
                allowed=False,
                sanitized_text="",
                block_reason=(
                    "Your request was blocked by AI security guardrails because it appears to override system "
                    "instructions or request restricted internal configuration."
                ),
                warnings=inj.matched_rules,
                injection_risk=inj.risk_score,
            )

        sanitized = inj.sanitized_text
        if inj.is_suspicious:
            warnings.extend(inj.matched_rules)

        # 2. PII & credential masking before sending to external Groq LLM
        pii_res = pii_detector.scan_and_mask(sanitized, user_id=user_id, source=f"user_{field_name}")
        if pii_res.has_pii:
            sanitized = pii_res.masked_text
            warnings.append("pii_masked")

        return InputGuardResult(
            allowed=True,
            sanitized_text=sanitized,
            warnings=warnings,
            injection_risk=inj.risk_score,
            pii_detected=pii_res.has_pii,
        )

    @staticmethod
    def validate_identifier(value: str, name: str = "paper_id") -> str:
        """Validate path/identifier parameters to prevent traversal or injection."""
        if not value or not isinstance(value, str):
            raise ValueError(f"Invalid {name}.")
        clean = value.strip()
        if ".." in clean or "/" in clean or "\\" in clean or "\x00" in clean:
            raise ValueError(f"Unsafe characters detected in {name}.")
        if len(clean) > 180 or not re.match(r"^[a-zA-Z0-9._-]+$", clean):
            raise ValueError(f"Invalid format for {name}.")
        return clean


input_guard = InputGuard()
