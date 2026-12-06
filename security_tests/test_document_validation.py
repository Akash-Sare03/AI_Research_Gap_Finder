"""Tests for DocumentScanner PDF validation, active-content blocking, traversal protection, and page limits (LLM05 / LLM10)."""

from pathlib import Path

from backend.security.document_scanner import document_scanner
from backend.security.security_config import security_config
from security_tests.conftest import build_minimal_pdf_bytes


def test_valid_minimal_pdf_passes_scan():
    pdf_bytes = build_minimal_pdf_bytes("Pradhan Mantri Fasal Bima Yojana agricultural crop insurance study.", num_pages=2)
    res = document_scanner.scan_pdf_bytes(pdf_bytes, "pmfby_report.pdf", user_id="user@example.com")
    assert res.valid is True, f"Expected valid PDF to pass, error={res.error_message}"
    assert res.page_count == 2
    assert res.safe_filename.endswith(".pdf")
    assert res.safe_filename != "pmfby_report.pdf"  # UUID suffix protects against filename collisions


def test_non_pdf_spoofed_extension_rejected():
    res = document_scanner.scan_pdf_bytes(b"MZ\x90\x00ThisIsAnExePayload", "malicious.pdf", user_id="attacker")
    assert res.valid is False
    assert "signature" in res.error_message.lower()


def test_path_traversal_filename_rejected_and_resolved_safely(tmp_path):
    pdf_bytes = build_minimal_pdf_bytes()
    res = document_scanner.scan_pdf_bytes(pdf_bytes, "../../etc/passwd.pdf", user_id="attacker")
    assert res.valid is False
    assert "traversal" in res.error_message.lower()

    # Even if forced into resolve_safe_upload_path, escaping upload dir raises ValueError
    try:
        document_scanner.resolve_safe_upload_path(tmp_path, "../escape.pdf")
        assert False, "Expected ValueError on path traversal escape"
    except ValueError:
        pass


def test_malicious_javascript_and_launch_pdf_blocked():
    js_pdf = build_minimal_pdf_bytes("Test", extra_catalog_entries="/OpenAction << /S /JavaScript /JS (app.alert(1)) >> ")
    res_js = document_scanner.scan_pdf_bytes(js_pdf, "evil_js.pdf", user_id="attacker")
    assert res_js.valid is False
    assert "active" in res_js.error_message.lower() or "javascript" in res_js.error_message.lower()

    launch_pdf = build_minimal_pdf_bytes("Test", extra_catalog_entries="/OpenAction << /S /Launch /F (cmd.exe) >> ")
    res_launch = document_scanner.scan_pdf_bytes(launch_pdf, "evil_launch.pdf", user_id="attacker")
    assert res_launch.valid is False


def test_oversized_and_page_bomb_pdf_rejected(monkeypatch):
    monkeypatch.setattr(security_config, "MAX_FILE_SIZE_MB", 1)
    big_bytes = b"%PDF-1.4\n" + (b"0" * (1024 * 1024 + 64))
    res_size = document_scanner.scan_pdf_bytes(big_bytes, "huge.pdf", user_id="attacker")
    assert res_size.valid is False
    assert "size" in res_size.error_message.lower()

    monkeypatch.setattr(security_config, "MAX_FILE_SIZE_MB", 50)
    monkeypatch.setattr(security_config, "MAX_PDF_PAGES", 3)
    many_pages_pdf = build_minimal_pdf_bytes("Page content", num_pages=5)
    res_pages = document_scanner.scan_pdf_bytes(many_pages_pdf, "bomb.pdf", user_id="attacker")
    assert res_pages.valid is False
    assert "page" in res_pages.error_message.lower()
