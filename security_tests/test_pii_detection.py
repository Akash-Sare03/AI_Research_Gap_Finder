"""Tests for PII and secret detection and masking across queries, chunks, and outputs (LLM02)."""

from backend.security.pii_detector import pii_detector


def test_api_keys_and_secrets_detected_and_masked():
    sample = (
        "My Groq key is gsk_AbCdEfGhIjKlMnOpQrStUvWx1234 and AWS key AKIAIOSFODNN7EXAMPLE "
        "plus jwt eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.SflKxwRJSMeKKF2QT4fwpMeJf36POk6yJV_adQssw5c"
    )
    res = pii_detector.scan_and_mask(sample, mask=True)
    assert res.has_secrets is True
    assert "gsk_AbCdEf" not in res.masked_text
    assert "AKIAIOSFODNN7EXAMPLE" not in res.masked_text
    assert "[REDACTED_GROQ_KEY]" in res.masked_text
    assert "[REDACTED_AWS_KEY]" in res.masked_text
    assert "[REDACTED_JWT]" in res.masked_text


def test_personal_email_phone_and_ssn_masked():
    text = "Contact farmer John Doe at john.doe@example.org or +1-555-867-5309, SSN 123-45-6789."
    res = pii_detector.scan_and_mask(text, mask=True)
    assert res.has_pii is True
    assert "john.doe@example.org" not in res.masked_text
    assert "555-867-5309" not in res.masked_text
    assert "123-45-6789" not in res.masked_text


def test_preserve_academic_emails_skips_institutional_addresses():
    text = "Authors: scholar@mit.edu, university@stanford.edu.uk, private: gsk_SecretKeyValue1234567890"
    res = pii_detector.scan_and_mask(text, mask=True, preserve_academic_emails=True)
    assert "scholar@mit.edu" in res.masked_text
    assert "gsk_SecretKeyValue" not in res.masked_text
