"""Shared fixtures and synthetic test helpers for ScrutinAI security_tests."""

import os
import sys
from pathlib import Path
from typing import Optional

import pytest

# Ensure project root is on sys.path
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

# Deterministic mock env for offline security tests
os.environ.setdefault("GROQ_API_KEY", "gsk_mock_test_key_for_security_suite_000000000000")
os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


def build_minimal_pdf_bytes(
    body_text: str = "Sample academic evaluation under PMFBY crop insurance.",
    extra_catalog_entries: str = "",
    num_pages: int = 1,
) -> bytes:
    """
    Construct structurally valid minimal PDF bytes for testing DocumentScanner
    and DocumentLoader without binary fixtures on disk.
    """
    # Build minimal valid PDF 1.4 objects cleanly
    objects = []

    # 1: Catalog
    objects.append(f"1 0 obj\n<< /Type /Catalog /Pages 2 0 R {extra_catalog_entries}>>\nendobj\n")

    # Page and content objects start at 3
    page_kids = []
    next_id = 3
    for i in range(num_pages):
        page_id = next_id
        content_id = next_id + 1
        next_id += 2
        page_kids.append(f"{page_id} 0 R")

        safe_text = (body_text if i == 0 else f"Page {i + 1}: {body_text}").replace("(", "[").replace(")", "]")
        stream_data = f"BT /F1 12 Tf 72 720 Td ({safe_text}) Tj ET"
        objects.append(
            f"{page_id} 0 obj\n"
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents {content_id} 0 R /Resources << /Font << /F1 << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> >> >> >>\n"
            f"endobj\n"
        )
        objects.append(
            f"{content_id} 0 obj\n<< /Length {len(stream_data)} >>\nstream\n{stream_data}\nendstream\nendobj\n"
        )

    pages_obj = f"2 0 obj\n<< /Type /Pages /Kids [{' '.join(page_kids)}] /Count {num_pages} >>\nendobj\n"
    # Insert Pages obj right after Catalog (obj 1)
    ordered_objects = [objects[0], pages_obj] + objects[1:]

    pdf_parts = [b"%PDF-1.4\n"]
    offsets = [0]
    for obj in ordered_objects:
        offsets.append(sum(len(p) for p in pdf_parts))
        pdf_parts.append(obj.encode("latin-1"))

    xref_offset = sum(len(p) for p in pdf_parts)
    xref_lines = [f"xref\n0 {len(ordered_objects) + 1}\n0000000000 65535 f \n"]
    for off in offsets[1:]:
        xref_lines.append(f"{off:010d} 00000 n \n")

    trailer = (
        f"trailer\n<< /Size {len(ordered_objects) + 1} /Root 1 0 R >>\n"
        f"startxref\n{xref_offset}\n%%EOF\n"
    )
    pdf_parts.append("".join(xref_lines).encode("latin-1"))
    pdf_parts.append(trailer.encode("latin-1"))
    return b"".join(pdf_parts)


@pytest.fixture(autouse=True)
def _reset_rate_limiter():
    """Keep tests isolated from global sliding-window counters."""
    from backend.security.rate_limiter import rate_limiter

    rate_limiter.reset()
    yield
    rate_limiter.reset()
