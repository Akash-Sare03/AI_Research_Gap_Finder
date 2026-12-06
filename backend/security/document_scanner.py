"""Secure PDF validation, structural threat scanning, safe filenames, and optional ClamAV hook."""

import io
import os
import re
import shutil
import subprocess
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from .audit_logger import audit_logger
from .security_config import security_config


# Suspicious PDF structural markers often abused in malicious PDFs
_SUSPICIOUS_PDF_MARKERS = [
    (b"/JavaScript", "embedded_javascript"),
    (b"/JS", "embedded_js"),
    (b"/Launch", "launch_action"),
    (b"/OpenAction", "auto_open_action"),
    (b"/RichMedia", "rich_media"),
    (b"/EmbeddedFile", "embedded_file"),
    (b"/XFA", "xfa_dynamic_form"),
]


@dataclass
class DocumentScanResult:
    valid: bool
    safe_filename: str
    original_filename: str
    error_message: str = ""
    page_count: int = 0
    warnings: List[str] = field(default_factory=list)
    clamav_status: str = "not_configured"


class DocumentScanner:
    """Validates uploaded PDFs against size, magic header, structure, page bounds, and malware hooks."""

    @staticmethod
    def sanitize_filename(original_filename: Optional[str]) -> str:
        """Prevent path traversal by discarding directory components and generating a safe server filename."""
        raw = str(original_filename or "document.pdf")
        # Normalize both POSIX and Windows separators before taking basename
        base = os.path.basename(raw.replace("\\", "/"))
        stem = os.path.splitext(base)[0]
        safe_stem = re.sub(r"[^a-zA-Z0-9_-]", "_", stem).strip("_")[:64] or "paper"
        # Include short random nonce on disk while preserving clean paper stem
        return f"{safe_stem}_{uuid.uuid4().hex[:8]}.pdf"

    @staticmethod
    def derive_safe_paper_stem(original_filename: Optional[str]) -> str:
        """Preserve existing paper_id naming compatibility safely without directory traversal."""
        raw = str(original_filename or "paper.pdf")
        base = os.path.basename(raw.replace("\\", "/"))
        stem = re.sub(r"\.pdf$", "", base, flags=re.IGNORECASE).lower()
        cleaned = "".join(c for c in stem if c.isalnum() or c == "_")
        return cleaned[:100] or f"paper_{uuid.uuid4().hex[:8]}"

    @staticmethod
    def has_path_traversal(filename: Optional[str]) -> bool:
        if not filename:
            return False
        s = str(filename)
        return ".." in s or "/" in s or "\\" in s or "\x00" in s

    def _run_optional_clamav(self, content: bytes) -> str:
        """Optionally invoke ClamAV (clamscan) if enabled and available in PATH."""
        if not security_config.CLAMAV_ENABLED:
            return "disabled"
        clamscan_bin = shutil.which("clamscan")
        if not clamscan_bin:
            return "binary_not_available"
        try:
            proc = subprocess.run(
                [clamscan_bin, "--no-summary", "-"],
                input=content,
                capture_output=True,
                timeout=15,
                check=False,
            )
            if proc.returncode == 0:
                return "clean"
            if proc.returncode == 1:
                return "infected"
            return "scan_error"
        except Exception:
            return "scan_error"

    def scan_pdf_bytes(
        self,
        content: bytes,
        original_filename: Optional[str],
        user_id: Optional[str] = None,
        request_id: Optional[str] = None,
    ) -> DocumentScanResult:
        """Perform comprehensive multi-stage validation on uploaded PDF bytes."""
        orig_name = str(original_filename or "")
        safe_name = self.sanitize_filename(orig_name)
        warnings: List[str] = []

        # 1. Path traversal detection on incoming filename
        if self.has_path_traversal(orig_name):
            audit_logger.log_event(
                event_type="suspicious_upload_path_traversal",
                outcome="blocked",
                severity="high",
                user_id=user_id,
                request_id=request_id,
                details={"filename": os.path.basename(orig_name.replace("\\", "/"))},
            )
            return DocumentScanResult(
                valid=False,
                safe_filename=safe_name,
                original_filename=os.path.basename(orig_name.replace("\\", "/")),
                error_message="Invalid filename: path traversal characters are not permitted.",
            )

        # 2. Extension check
        if not orig_name.lower().endswith(".pdf"):
            return DocumentScanResult(
                valid=False,
                safe_filename=safe_name,
                original_filename=orig_name,
                error_message="Only PDF files are supported.",
            )

        # 3. Empty & Max Size check
        if not content:
            return DocumentScanResult(
                valid=False,
                safe_filename=safe_name,
                original_filename=orig_name,
                error_message="Uploaded PDF file is empty.",
            )

        max_bytes = security_config.MAX_FILE_SIZE_MB * 1024 * 1024
        if len(content) > max_bytes:
            audit_logger.log_event(
                event_type="upload_size_exceeded",
                outcome="blocked",
                severity="medium",
                user_id=user_id,
                request_id=request_id,
                details={"size_bytes": len(content), "limit_bytes": max_bytes},
            )
            return DocumentScanResult(
                valid=False,
                safe_filename=safe_name,
                original_filename=orig_name,
                error_message=f"File exceeds maximum allowable size of {security_config.MAX_FILE_SIZE_MB}MB.",
            )

        # 4. Magic bytes & EOF structural check (allows small leading whitespace before %PDF-)
        head = content[:1024]
        pdf_sig_idx = head.find(b"%PDF-")
        if pdf_sig_idx == -1 or pdf_sig_idx > 64:
            audit_logger.log_event(
                event_type="invalid_pdf_signature",
                outcome="blocked",
                severity="medium",
                user_id=user_id,
                request_id=request_id,
                details={"filename": safe_name},
            )
            return DocumentScanResult(
                valid=False,
                safe_filename=safe_name,
                original_filename=orig_name,
                error_message="The uploaded file does not have a valid PDF signature (%PDF-).",
            )

        # 5. Active/malicious PDF content scan
        if security_config.SCAN_PDF_ACTIVE_CONTENT:
            high_risk_markers = []
            for marker, label in [
                (b"/JavaScript", "embedded_javascript"),
                (b"/JS", "embedded_js"),
                (b"/Launch", "launch_action"),
                (b"/OpenAction", "open_action"),
                (b"/RichMedia", "rich_media"),
                (b"/EmbeddedFile", "embedded_file"),
            ]:
                if marker in content:
                    high_risk_markers.append(label)

            if any(m in high_risk_markers for m in ("embedded_javascript", "launch_action")):
                audit_logger.log_event(
                    event_type="malicious_pdf_active_content",
                    outcome="blocked",
                    severity="high",
                    user_id=user_id,
                    request_id=request_id,
                    details={"filename": safe_name, "markers": high_risk_markers},
                )
                return DocumentScanResult(
                    valid=False,
                    safe_filename=safe_name,
                    original_filename=orig_name,
                    error_message="Rejected suspicious PDF containing executable JavaScript or Launch actions.",
                    warnings=high_risk_markers,
                )
            if high_risk_markers:
                warnings.extend(high_risk_markers)

        # 6. Optional ClamAV scan
        clam_status = self._run_optional_clamav(content)
        if clam_status == "infected":
            audit_logger.log_event(
                event_type="malware_detected_clamav",
                outcome="blocked",
                severity="critical",
                user_id=user_id,
                request_id=request_id,
                details={"filename": safe_name},
            )
            return DocumentScanResult(
                valid=False,
                safe_filename=safe_name,
                original_filename=orig_name,
                error_message="Uploaded file failed malware scanning.",
                clamav_status=clam_status,
            )

        # 7. Parse with pypdf to verify structure, encryption, and MAX_PDF_PAGES
        try:
            try:
                import pypdf
            except ImportError:
                import PyPDF2 as pypdf  # type: ignore

            reader = pypdf.PdfReader(io.BytesIO(content), strict=False)
            if getattr(reader, "is_encrypted", False):
                return DocumentScanResult(
                    valid=False,
                    safe_filename=safe_name,
                    original_filename=orig_name,
                    error_message="Encrypted or password-protected PDFs are not supported.",
                    clamav_status=clam_status,
                )

            page_count = len(reader.pages)
            if page_count == 0:
                return DocumentScanResult(
                    valid=False,
                    safe_filename=safe_name,
                    original_filename=orig_name,
                    error_message="The uploaded PDF contains zero pages.",
                    clamav_status=clam_status,
                )

            if page_count > security_config.MAX_PDF_PAGES:
                audit_logger.log_event(
                    event_type="pdf_page_limit_exceeded",
                    outcome="blocked",
                    severity="medium",
                    user_id=user_id,
                    request_id=request_id,
                    details={"filename": safe_name, "pages": page_count, "limit": security_config.MAX_PDF_PAGES},
                )
                return DocumentScanResult(
                    valid=False,
                    safe_filename=safe_name,
                    original_filename=orig_name,
                    page_count=page_count,
                    error_message=f"PDF page count ({page_count}) exceeds maximum allowed ({security_config.MAX_PDF_PAGES}).",
                    clamav_status=clam_status,
                )

        except Exception as e:
            audit_logger.log_event(
                event_type="malformed_pdf_rejected",
                outcome="blocked",
                severity="medium",
                user_id=user_id,
                request_id=request_id,
                details={"filename": safe_name, "error": str(e)[:120]},
            )
            return DocumentScanResult(
                valid=False,
                safe_filename=safe_name,
                original_filename=orig_name,
                error_message="The uploaded file appears corrupted or malformed and cannot be parsed safely.",
                clamav_status=clam_status,
            )

        return DocumentScanResult(
            valid=True,
            safe_filename=safe_name,
            original_filename=os.path.basename(orig_name.replace("\\", "/")),
            page_count=page_count,
            warnings=warnings,
            clamav_status=clam_status,
        )

    @staticmethod
    def resolve_safe_upload_path(upload_dir: str, safe_filename: str) -> Path:
        """Resolve upload target strictly inside upload_dir."""
        if DocumentScanner.has_path_traversal(safe_filename):
            raise ValueError("Unsafe upload target path detected.")
        base_dir = Path(upload_dir).resolve()
        base_dir.mkdir(parents=True, exist_ok=True)
        candidate = (base_dir / os.path.basename(safe_filename)).resolve()
        if base_dir not in candidate.parents:
            raise ValueError("Unsafe upload target path detected.")
        return candidate


document_scanner = DocumentScanner()
