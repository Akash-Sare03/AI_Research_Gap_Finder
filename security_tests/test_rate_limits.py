"""Tests for sliding-window API rate limits and daily LLM budget caps (LLM10 / Unbounded Consumption)."""

from backend.core.auth import GuestQuotaTracker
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


def test_guest_quota_tracker_per_user_and_shared_pool_caps():
    tracker = GuestQuotaTracker(max_free_ops=3, max_global_daily_ops=5)
    # Guest 1 uses 3 trials -> 4th is blocked for user_trial_exhausted
    for _ in range(3):
        assert tracker.check_and_increment("guest_1.2.3.4")["allowed"] is True
    r_block_u1 = tracker.check_and_increment("guest_1.2.3.4")
    assert r_block_u1["allowed"] is False
    assert r_block_u1["reason"] == "user_trial_exhausted"

    # Guest 2 gets remaining 2 global ops, then hits shared global pool cap
    assert tracker.check_and_increment("guest_5.6.7.8")["allowed"] is True
    assert tracker.check_and_increment("guest_5.6.7.8")["allowed"] is True
    r_block_global = tracker.check_and_increment("guest_5.6.7.8")
    assert r_block_global["allowed"] is False
    assert r_block_global["reason"] == "global_pool_exhausted"
