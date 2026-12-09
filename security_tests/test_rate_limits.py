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


def test_guest_quota_persists_to_disk_syncs_hint_and_marks_dev_key_exhausted(tmp_path):
    q_file = tmp_path / "guest_quota.json"
    t1 = GuestQuotaTracker(max_free_ops=12, storage_path=q_file)
    for _ in range(4):
        assert t1.check_and_increment("guest_10.0.0.1", extra_client_id="guest_bid_abc12345")["allowed"] is True

    # New instance simulates container restart reading persisted quota file
    t2 = GuestQuotaTracker(max_free_ops=12, storage_path=q_file)
    st = t2.get_status("guest_10.0.0.1")
    assert st["used"] == 4
    assert st["remaining"] == 8

    # Fresh cold tracker without file syncs higher client used_hint cleanly (never jumps back to 12)
    t_cold = GuestQuotaTracker(max_free_ops=12)
    st_hint = t_cold.get_status("guest_10.0.0.99", used_hint=10)
    assert st_hint["used"] == 10
    assert st_hint["remaining"] == 2

    # Upstream developer key exhaustion forces remaining=0 across status & increment
    t2.mark_developer_key_exhausted(is_daily_limit=True, reason="Rate limit reached: Tokens per Day (TPD)")
    t3 = GuestQuotaTracker(max_free_ops=12, storage_path=q_file)
    st_ex = t3.get_status("guest_new_ip")
    assert st_ex["remaining"] == 0
    assert st_ex["dev_key_exhausted"] is True
    assert st_ex["is_daily_limit"] is True
    inc_ex = t3.check_and_increment("guest_new_ip")
    assert inc_ex["allowed"] is False
    assert inc_ex["reason"] == "dev_key_daily_exhausted"
