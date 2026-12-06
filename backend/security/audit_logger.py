"""Structured JSON security audit logger with automatic secret & PII redaction."""

import hashlib
import json
import os
import re
import tempfile
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from ..core.config import Config
from .security_config import security_config


_SENSITIVE_KEY_PATTERNS = re.compile(
    r"(api_?key|secret|token|password|passwd|credential|authorization|prompt|raw_text|document_text|chunk_text)",
    re.IGNORECASE,
)

_SECRET_VALUE_PATTERNS = [
    (re.compile(r"gsk_[A-Za-z0-9]{16,}"), "[REDACTED_GROQ_KEY]"),
    (re.compile(r"sk-[A-Za-z0-9_-]{16,}"), "[REDACTED_API_KEY]"),
    (re.compile(r"tvly-[A-Za-z0-9_-]{12,}"), "[REDACTED_TAVILY_KEY]"),
    (re.compile(r"Bearer\s+[A-Za-z0-9._-]{16,}", re.IGNORECASE), "Bearer [REDACTED_TOKEN]"),
    (re.compile(r"eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}"), "[REDACTED_JWT]"),
]


def _redact_string(value: str, max_len: int = 160) -> str:
    cleaned = value
    for pattern, repl in _SECRET_VALUE_PATTERNS:
        cleaned = pattern.sub(repl, cleaned)
    if len(cleaned) > max_len:
        cleaned = cleaned[:max_len] + "...[truncated]"
    return cleaned


def _sanitize_metadata(data: Any, depth: int = 0) -> Any:
    if depth > 4:
        return "[nested]"
    if isinstance(data, dict):
        sanitized: Dict[str, Any] = {}
        for k, v in data.items():
            key_str = str(k)
            if _SENSITIVE_KEY_PATTERNS.search(key_str):
                sanitized[key_str] = "[REDACTED]"
            else:
                sanitized[key_str] = _sanitize_metadata(v, depth + 1)
        return sanitized
    if isinstance(data, (list, tuple)):
        return [_sanitize_metadata(item, depth + 1) for item in data[:20]]
    if isinstance(data, str):
        return _redact_string(data)
    return data


def _anonymize_user_id(user_id: Optional[str]) -> str:
    if not user_id:
        return "anonymous"
    clean = str(user_id).strip().lower()
    if clean in ("guest", "anonymous", "system"):
        return clean
    digest = hashlib.sha256(clean.encode("utf-8")).hexdigest()[:12]
    return f"usr_{digest}"


class SecurityAuditLogger:
    """Thread-safe structured JSON-Lines security event logger."""

    def __init__(self, log_path: Optional[str] = None, max_memory_events: int = 500):
        default_dir = os.path.join(tempfile.gettempdir(), "logs") if Config.IS_SERVERLESS else os.path.join(Config.DATA_DIR, "logs")
        self.log_path = Path(log_path) if log_path else Path(default_dir) / "security_audit.jsonl"
        self.max_memory_events = max_memory_events
        self._lock = threading.Lock()
        self._recent_events: List[Dict[str, Any]] = []
        try:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
        except Exception:
            pass

    def log_event(
        self,
        event_type: str,
        outcome: str = "detected",
        severity: str = "medium",
        user_id: Optional[str] = None,
        request_id: Optional[str] = None,
        details: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Record a sanitized security event without exposing secrets or full user prompts."""
        event = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "event_type": str(event_type),
            "severity": str(severity).lower(),
            "outcome": str(outcome),
            "request_id": request_id or uuid.uuid4().hex[:12],
            "user_ref": _anonymize_user_id(user_id),
            "details": _sanitize_metadata(details or {}),
        }

        if not security_config.SECURITY_LOGGING_ENABLED:
            return event

        with self._lock:
            self._recent_events.append(event)
            if len(self._recent_events) > self.max_memory_events:
                self._recent_events = self._recent_events[-self.max_memory_events :]
            try:
                with open(self.log_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(event, separators=(",", ":")) + "\n")
            except Exception:
                # Never crash core workflow due to filesystem logging limitations
                pass
        return event

    def get_recent_events(self, limit: int = 50, event_type: Optional[str] = None) -> List[Dict[str, Any]]:
        """Return recent sanitized audit events from memory."""
        with self._lock:
            events = list(self._recent_events)
        if event_type:
            events = [e for e in events if e.get("event_type") == event_type]
        return events[-max(1, min(limit, self.max_memory_events)) :]


audit_logger = SecurityAuditLogger()
