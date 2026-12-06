"""Tests for sliding-window API rate limits and daily LLM budget caps (LLM10 / Unbounded Consumption)."""

from backend.security.rate_limiter import SlidingWindowRateLimiter
from backend.security.security_config import security_config


def test_sliding_window_rate_limit_blocks_after_threshold():
    limiter = SlidingWindowRateLimiter()
    client = "198.51.100.10"
    for _ in range(5):
        allowed, retry_after = limiter.check_rate_limit(client, max_per_minute=5, bucket="qa")
        assert allowed is True
        assert retry_after == 0

    blocked, retry_after = limiter.check_rate_limit(client, max_per_minute=5, bucket="qa")
    assert blocked is False
    assert retry_after >= 1


def test_daily_llm_budget_enforced(monkeypatch):
    limiter = SlidingWindowRateLimiter()
    monkeypatch.setattr(security_config, "MAX_DAILY_LLM_BUDGET", 3)

    for expected_rem in (2, 1, 0):
        allowed, rem = limiter.check_and_increment_daily_budget("guest")
        assert allowed is True
        assert rem == expected_rem

    allowed, rem = limiter.check_and_increment_daily_budget("guest")
    assert allowed is False
    assert rem == 0
