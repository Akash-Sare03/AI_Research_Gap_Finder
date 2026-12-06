"""Tests for query length bounds, context chunk/token caps, and identifier sanitization (LLM10)."""

import pytest

from backend.security.input_guard import input_guard
from backend.security.retrieval_guard import retrieval_guard
from backend.security.security_config import security_config


def test_excessively_long_query_blocked(monkeypatch):
    monkeypatch.setattr(security_config, "MAX_INPUT_CHARS", 200)
    res = input_guard.validate_query("A" * 250, user_id="u1")
    assert res.allowed is False
    assert "maximum allowed length" in res.block_reason.lower()


def test_identifier_validation_rejects_traversal_and_special_chars():
    assert input_guard.validate_identifier("road_tv_paper_2025") == "road_tv_paper_2025"
    with pytest.raises(ValueError):
        input_guard.validate_identifier("../../secret")
    with pytest.raises(ValueError):
        input_guard.validate_identifier("paper; DROP TABLE chunks;")


def test_retrieval_guard_caps_chunk_count_and_context_chars(monkeypatch):
    monkeypatch.setattr(security_config, "MAX_CHUNKS_PER_QUERY", 4)
    monkeypatch.setattr(security_config, "MAX_CONTEXT_TOKENS", 500)  # ~2000 chars budget
    chunks = [
        {
            "id": f"c_{i}",
            "text": ("Economic analysis of crop insurance coverage. " * 15),  # ~675 chars
            "metadata": {"paper_id": "pmfby", "page_number": i + 1, "user_id": "guest"},
        }
        for i in range(10)
    ]
    res = retrieval_guard.authorize_paper_chunks(chunks, user_id="guest")
    assert len(res.authorized_chunks) <= 4
    assert res.total_chars <= 2000 + 700  # Stops once budget exceeded
