"""Tests for cross-tenant document isolation, encrypted key storage, auth hardening, and zero-secret status (LLM02 / OWASP RAG)."""

from pathlib import Path
import pytest

from backend.core.auth import UserStore, encrypt_api_key, decrypt_api_key, mask_api_key
from backend.security.retrieval_guard import retrieval_guard
from backend.security.security_config import security_config, reload_security_config
from backend.vectorstore.chroma_store import LightweightVectorStore


def test_cross_user_chunk_authorization_denied():
    chunks = [
        {
            "id": "u_a_1",
            "text": "Confidential clinical trial results for User A.",
            "metadata": {"paper_id": "trial_a", "page_number": 1, "user_id": "alice@example.com"},
        },
        {
            "id": "u_b_1",
            "text": "Public summary for User B.",
            "metadata": {"paper_id": "trial_b", "page_number": 1, "user_id": "bob@example.com"},
        },
    ]
    res_alice = retrieval_guard.authorize_paper_chunks(chunks, user_id="alice@example.com")
    assert len(res_alice.authorized_chunks) == 1
    assert res_alice.denied_count == 1
    assert res_alice.authorized_chunks[0]["metadata"]["user_id"] == "alice@example.com"

    res_guest = retrieval_guard.authorize_paper_chunks(chunks, user_id="guest")
    assert len(res_guest.authorized_chunks) == 0
    assert res_guest.denied_count == 2


def test_sqlite_vectorstore_enforces_user_isolation(tmp_path):
    store = LightweightVectorStore(persist_dir=str(tmp_path))
    store.add_chunks(
        [
            {
                "id": "alice_c1",
                "text": "Alice proprietary PMFBY evaluation dataset findings",
                "embedding": [1.0, 0.0, 0.0],
                "metadata": {"paper_id": "pmfby_2025", "user_id": "alice@example.com", "title": "PMFBY Alice"},
            },
            {
                "id": "bob_c1",
                "text": "Bob completely separate climate modeling results",
                "embedding": [0.9, 0.1, 0.0],
                "metadata": {"paper_id": "climate_2025", "user_id": "bob@example.com", "title": "Climate Bob"},
            },
        ]
    )

    # Alice cannot read Bob's paper chunks or delete Bob's paper
    assert store.get_paper_chunks("climate_2025", user_id="alice@example.com") == []
    assert store.paper_exists_for_other_user("climate_2025", user_id="alice@example.com") is True
    assert store.delete_paper("climate_2025", user_id="alice@example.com") is False
    assert len(store.get_paper_chunks("climate_2025", user_id="bob@example.com")) == 1

    # Search scoped to Alice never returns Bob's document
    hits = store.search([1.0, 0.0, 0.0], top_k=5, user_id="alice@example.com")
    assert all(h["metadata"]["user_id"] == "alice@example.com" for h in hits)


def test_api_key_encrypted_at_rest_and_masked(tmp_path):
    store = UserStore(storage_path=str(tmp_path / "users.json"))
    store.register_user("alice@example.com", "StrongPass!123", "Alice")
    raw_secret = "gsk_superSecretProductionKey9876543210"
    store.set_user_api_key("alice@example.com", raw_secret)

    # Raw JSON file must NOT contain plaintext Groq key
    disk_text = (tmp_path / "users.json").read_text(encoding="utf-8")
    assert raw_secret not in disk_text
    assert "enc:v1:" in disk_text

    # Decrypted retrieval for backend use works cleanly while sanitized profile masks key
    loaded = store.get_user("alice@example.com")
    assert loaded["api_key"] == raw_secret
    sanitized = store._sanitize_user(loaded)
    assert raw_secret not in str(sanitized)
    assert sanitized["masked_key"] == mask_api_key(raw_secret)
    assert encrypt_api_key("") == ""
    assert decrypt_api_key("enc:v1:invalid") == ""


def test_auth_account_takeover_and_unverified_google_blocked(tmp_path, monkeypatch):
    monkeypatch.setenv("ALLOW_UNVERIFIED_GOOGLE_AUTH", "false")
    reload_security_config()
    store = UserStore(storage_path=str(tmp_path / "users.json"))

    # Auto-create on login removed: unknown user returns None
    assert store.authenticate_user("unknown@example.com", "AnyPass123") is None

    # Unverified Google login blocked when ALLOW_UNVERIFIED_GOOGLE_AUTH=False
    with pytest.raises(PermissionError):
        store.authenticate_google_user("victim@example.com", verified_identity=False)

    # Even if ALLOW_UNVERIFIED_GOOGLE_AUTH is enabled, verified Google account cannot be logged into via random password
    monkeypatch.setenv("ALLOW_UNVERIFIED_GOOGLE_AUTH", "true")
    reload_security_config()
    store.authenticate_google_user("oauthuser@example.com", verified_identity=False)
    assert store.authenticate_user("oauthuser@example.com", "attacker_chosen_pass") is None

    # Restore default
    monkeypatch.setenv("ALLOW_UNVERIFIED_GOOGLE_AUTH", "false")
    reload_security_config()
    assert security_config.ALLOW_UNVERIFIED_GOOGLE_AUTH is False
