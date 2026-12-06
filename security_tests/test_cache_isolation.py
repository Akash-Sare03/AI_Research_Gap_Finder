"""Tests for per-user memory and disk cache isolation across workspaces."""

from pathlib import Path

from backend.services.research_service import ResearchService


def test_cache_keys_and_disk_paths_isolated_per_user(tmp_path, monkeypatch):
    # Create lightweight service instance pointing cache_dir to tmp_path
    svc = ResearchService.__new__(ResearchService)
    svc.cache_dir = Path(tmp_path)
    svc._paper_analyses = {}
    svc._simplified_summaries = {}
    svc._novel_discoveries = {}
    svc._comparisons = {}
    svc._qa_caches = {}

    class _MockStore:
        def paper_exists_for_other_user(self, paper_id, user_id=None):
            return user_id == "guest"

    svc.vectorstore = _MockStore()

    alice_path = svc._get_cache_path("analysis", "pmfby_2025", user_id="alice@example.com")
    bob_path = svc._get_cache_path("analysis", "pmfby_2025", user_id="bob@example.com")
    guest_path = svc._get_cache_path("analysis", "pmfby_2025", user_id="guest")

    assert alice_path != bob_path
    assert alice_path != guest_path
    assert bob_path != guest_path

    # Write Alice's cached data and confirm Bob/Guest cannot read it
    svc._write_disk_cache("analysis", "pmfby_2025", {"secret": "Alice Only"}, user_id="alice@example.com")
    assert svc._read_disk_cache("analysis", "pmfby_2025", user_id="alice@example.com") == {"secret": "Alice Only"}
    assert svc._read_disk_cache("analysis", "pmfby_2025", user_id="bob@example.com") is None
    assert svc._read_disk_cache("analysis", "pmfby_2025", user_id="guest") is None

    # Evicting Bob's cache does NOT evict Alice's cache
    svc._evict_paper_cache("pmfby_2025", user_id="bob@example.com")
    assert svc._read_disk_cache("analysis", "pmfby_2025", user_id="alice@example.com") == {"secret": "Alice Only"}
