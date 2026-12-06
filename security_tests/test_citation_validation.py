"""Tests for citation page-range verification, grounding detection, and evidence tiering (LLM09)."""

from backend.security.citation_validator import citation_validator


def test_out_of_range_page_citation_flagged_and_sanitized():
    chunks = [
        {
            "id": "c1",
            "text": "The PMFBY evaluation used district-level Kharif crop yield records across 12 states.",
            "metadata": {"paper_id": "pmfby", "page_number": 4, "total_pages": 15},
        }
    ]
    response = "District-level Kharif crop yield records were analyzed [Page 4] and extended in [Page 999]."
    report = citation_validator.validate_citations(response, chunks, total_pages=15, source_layer="explicit")
    assert report.valid is False
    assert 999 in report.invalid_pages
    assert 4 in report.cited_pages

    sanitized = citation_validator.sanitize_out_of_range_pages(response, report.invalid_pages)
    assert "[Page 999]" not in sanitized
    assert "unverified page reference" in sanitized
    assert "[Page 4]" in sanitized


def test_grounded_citations_pass_validation():
    chunks = [
        {
            "id": "c1",
            "text": "Empirical results indicate claim settlement delays dropped by 18 days using satellite yield indices.",
            "metadata": {"paper_id": "pmfby", "page_number": 7, "total_pages": 12},
        }
    ]
    response = "Satellite yield indices reduced claim settlement delays by 18 days [Page 7]."
    report = citation_validator.validate_citations(response, chunks, total_pages=12, source_layer="explicit")
    assert report.valid is True
    assert report.invalid_pages == []
    assert report.evidence_tier in ("evidence_backed", "reasonable_interpretation")
