"""Sliding-window API rate limiter and daily LLM call budget enforcement."""

import threading
import time
from collections import defaultdict, deque
from datetime import datetime, timezone
from typing import Deque, Dict, Optional, Tuple

from .audit_logger import audit_logger
from .security_config import security_config


class SlidingWindowRateLimiter:
    """Thread-safe per-client sliding-window rate limiter and daily LLM budget tracker."""

    def __init__(self):
        self._lock = threading.Lock()
        self._requests: Dict[str, Deque[float]] = defaultdict(deque)
        self._daily_llm_calls: Dict[str, Tuple[str, int]] = {}

    def check_rate_limit(
        self,
        client_key: str,
        max_per_minute: Optional[int] = None,
        bucket: str = "general",
        user_id: Optional[str] = None,
    ) -> Tuple[bool, int]:
        """Return (allowed, retry_after_seconds)."""
        limit = max_per_minute or security_config.MAX_REQUESTS_PER_MINUTE
        now = time.time()
        window_start = now - 60.0
        key = f"{bucket}:{client_key}"

        with self._lock:
            q = self._requests[key]
            while q and q[0] < window_start:
                q.popleft()
            if len(q) >= limit:
                retry_after = max(1, int(60 - (now - q[0])))
                audit_logger.log_event(
                    event_type="rate_limit_exceeded",
                    outcome="blocked",
                    severity="medium",
                    user_id=user_id,
                    details={"bucket": bucket, "limit_per_min": limit},
                )
                return False, retry_after
            q.append(now)
            return True, 0

    def check_and_increment_daily_budget(self, user_scope: str) -> Tuple[bool, int]:
        """Enforce MAX_DAILY_LLM_BUDGET across calls."""
        limit = security_config.MAX_DAILY_LLM_BUDGET
        today = datetime.now(timezone.utc).strftime("%Y-%m-%d")

        with self._lock:
            rec_date, count = self._daily_llm_calls.get(user_scope, (today, 0))
            if rec_date != today:
                count = 0
            if count >= limit:
                audit_logger.log_event(
                    event_type="daily_llm_budget_exceeded",
                    outcome="blocked",
                    severity="high",
                    user_id=user_scope,
                    details={"count": count, "limit": limit},
                )
                return False, 0
            count += 1
            self._daily_llm_calls[user_scope] = (today, count)
            return True, max(0, limit - count)

    def reset(self):
        """Reset counters (for tests)."""
        with self._lock:
            self._requests.clear()
            self._daily_llm_calls.clear()


rate_limiter = SlidingWindowRateLimiter()
