# backend/core/auth.py

import base64
import hashlib
import hmac
import json
import os
import re
import secrets
import threading
import time
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, Optional

from fastapi import Depends, Header, HTTPException, Request

from ..security.audit_logger import audit_logger
from ..security.security_config import security_config
from .config import Config

try:
    from filelock import FileLock
except ImportError:
    FileLock = None


def hash_password(password: str) -> str:
    """Generate secure salted PBKDF2-SHA256 password hash."""
    salt = secrets.token_hex(16)
    pwd_hash = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        salt.encode("utf-8"),
        100000,
    ).hex()
    return f"{salt}${pwd_hash}"


def verify_password(password: str, stored_hash: str) -> bool:
    """Verify password against stored salt$hash."""
    if not stored_hash or "$" not in stored_hash:
        return False
    try:
        salt, expected_hash = stored_hash.split("$", 1)
        actual_hash = hashlib.pbkdf2_hmac(
            "sha256",
            password.encode("utf-8"),
            salt.encode("utf-8"),
            100000,
        ).hex()
        return hmac.compare_digest(expected_hash, actual_hash)
    except Exception:
        return False


# -----------------------------------------------------------------------------
# Authenticated Encryption at Rest for Stored User API Keys (Zero-Dependency)
# -----------------------------------------------------------------------------
def _derive_key_pair() -> tuple[bytes, bytes]:
    master = Config.SECRET_KEY.encode("utf-8")
    enc_key = hashlib.sha256(b"scrutinai-enc:" + master).digest()
    mac_key = hashlib.sha256(b"scrutinai-mac:" + master).digest()
    return enc_key, mac_key


def _xor_keystream(data: bytes, enc_key: bytes, nonce: bytes) -> bytes:
    out = bytearray(len(data))
    counter = 0
    offset = 0
    while offset < len(data):
        block = hashlib.sha256(enc_key + nonce + counter.to_bytes(4, "big")).digest()
        take = min(len(block), len(data) - offset)
        for i in range(take):
            out[offset + i] = data[offset + i] ^ block[i]
        offset += take
        counter += 1
    return bytes(out)


def encrypt_api_key(plaintext_key: str) -> str:
    """Encrypt user API key with random nonce + SHA-256 stream + HMAC-SHA256 tag."""
    clean = (plaintext_key or "").strip()
    if not clean:
        return ""
    if clean.startswith("enc:v1:"):
        return clean
    enc_key, mac_key = _derive_key_pair()
    nonce = secrets.token_bytes(16)
    cipher = _xor_keystream(clean.encode("utf-8"), enc_key, nonce)
    tag = hmac.new(mac_key, nonce + cipher, hashlib.sha256).digest()
    payload = base64.urlsafe_b64encode(nonce + tag + cipher).decode("utf-8")
    return f"enc:v1:{payload}"


def decrypt_api_key(stored_value: Optional[str]) -> str:
    """Decrypt stored API key (supports legacy plaintext keys transparently)."""
    if not stored_value:
        return ""
    val = stored_value.strip()
    if not val.startswith("enc:v1:"):
        return val
    try:
        raw = base64.urlsafe_b64decode(val[len("enc:v1:") :].encode("utf-8"))
        if len(raw) < 48:
            return ""
        nonce, tag, cipher = raw[:16], raw[16:48], raw[48:]
        enc_key, mac_key = _derive_key_pair()
        expected_tag = hmac.new(mac_key, nonce + cipher, hashlib.sha256).digest()
        if not hmac.compare_digest(tag, expected_tag):
            return ""
        plain = _xor_keystream(cipher, enc_key, nonce)
        return plain.decode("utf-8")
    except Exception:
        return ""


class UserStore:
    """Thread-safe persistent JSON user repository with encrypted API keys and lock protection."""

    def __init__(self, storage_path: Optional[str] = None):
        if storage_path:
            self.path = Path(storage_path)
        else:
            self.path = Path(Config.DATA_DIR) / "users.json"

        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._thread_lock = threading.Lock()
        self._file_lock = FileLock(str(self.path) + ".lock") if FileLock else None
        if not self.path.exists():
            self._save({})

    def _load(self) -> Dict[str, Dict[str, Any]]:
        try:
            with self._thread_lock:
                if self._file_lock:
                    with self._file_lock:
                        return self._read_json()
                return self._read_json()
        except Exception as e:
            print(f"Warning loading user store: {e}")
        return {}

    def _read_json(self) -> Dict[str, Dict[str, Any]]:
        if self.path.exists():
            with open(self.path, "r", encoding="utf-8") as f:
                return json.load(f)
        return {}

    def _save(self, data: Dict[str, Dict[str, Any]]):
        try:
            with self._thread_lock:
                if self._file_lock:
                    with self._file_lock:
                        self._write_json(data)
                else:
                    self._write_json(data)
        except Exception as e:
            print(f"Error saving user store: {e}")

    def _write_json(self, data: Dict[str, Dict[str, Any]]):
        tmp_path = self.path.with_suffix(".tmp")
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
        os.replace(tmp_path, self.path)

    def get_user(self, email: str) -> Optional[Dict[str, Any]]:
        normalized = email.strip().lower()
        users = self._load()
        user = users.get(normalized)
        if user:
            # Return a shallow copy with decrypted API key for internal backend callers only
            copy_u = dict(user)
            copy_u["api_key"] = decrypt_api_key(user.get("api_key", ""))
            return copy_u
        return None

    def register_user(self, email: str, password: str, name: Optional[str] = None) -> Dict[str, Any]:
        """Register a new user account with salted PBKDF2 password hash."""
        normalized = email.strip().lower()
        users = self._load()
        now_str = datetime.now().isoformat()

        if normalized in users and users[normalized].get("password_hash"):
            raise ValueError("An account with this email already exists. Please sign in instead.")

        pwd_hash = hash_password(password)
        if normalized in users:
            users[normalized]["password_hash"] = pwd_hash
            if name:
                users[normalized]["name"] = name.strip()
            users[normalized]["last_login"] = now_str
        else:
            users[normalized] = {
                "user_id": normalized,
                "email": normalized,
                "name": name.strip() if name else normalized.split("@")[0],
                "password_hash": pwd_hash,
                "auth_provider": "password",
                "api_key": "",
                "created_at": now_str,
                "last_login": now_str,
            }

        self._save(users)
        return self._sanitize_user(users[normalized])

    def authenticate_user(self, email: str, password: str) -> Optional[Dict[str, Any]]:
        """Authenticate an existing user with email and password."""
        normalized = email.strip().lower()
        users = self._load()
        user = users.get(normalized)
        now_str = datetime.now().isoformat()

        if not user:
            audit_logger.log_event(
                event_type="auth_login_failed",
                outcome="denied",
                severity="medium",
                user_id=normalized,
                details={"reason": "unknown_account"},
            )
            return None

        stored_hash = user.get("password_hash", "")
        if not stored_hash:
            # Never allow password login to overwrite a Google/OAuth-only account
            audit_logger.log_event(
                event_type="auth_login_failed",
                outcome="denied",
                severity="high",
                user_id=normalized,
                details={"reason": "password_not_configured_for_oauth_account"},
            )
            return None

        if not verify_password(password, stored_hash):
            audit_logger.log_event(
                event_type="auth_login_failed",
                outcome="denied",
                severity="medium",
                user_id=normalized,
                details={"reason": "invalid_password"},
            )
            return None

        user["last_login"] = now_str
        self._save(users)
        return self._sanitize_user(user)

    def authenticate_google_user(
        self,
        email: str,
        name: Optional[str] = None,
        picture: Optional[str] = None,
        verified_identity: bool = False,
    ) -> Dict[str, Any]:
        """Sign in or register user via verified Google OAuth identity."""
        normalized = email.strip().lower()
        users = self._load()
        now_str = datetime.now().isoformat()

        if not verified_identity and not security_config.ALLOW_UNVERIFIED_GOOGLE_AUTH:
            audit_logger.log_event(
                event_type="auth_google_rejected",
                outcome="denied",
                severity="high",
                user_id=normalized,
                details={"reason": "missing_or_invalid_google_credential"},
            )
            raise PermissionError("Google Sign-In requires a verified Google OAuth credential token.")

        if normalized not in users:
            users[normalized] = {
                "user_id": normalized,
                "email": normalized,
                "name": name.strip() if name else normalized.split("@")[0],
                "picture": picture or "",
                "password_hash": "",
                "auth_provider": "google",
                "api_key": "",
                "created_at": now_str,
                "last_login": now_str,
            }
        else:
            # Prevent unverified demo mode from accessing an existing password-protected account
            if not verified_identity and users[normalized].get("password_hash"):
                raise PermissionError("This account uses password authentication. Please sign in with your password.")
            users[normalized]["last_login"] = now_str
            if name:
                users[normalized]["name"] = name
            if picture:
                users[normalized]["picture"] = picture

        self._save(users)
        return self._sanitize_user(users[normalized])

    def set_user_api_key(self, email: str, api_key: str) -> Dict[str, Any]:
        """Save user's private Groq API key encrypted at rest."""
        normalized = email.strip().lower()
        users = self._load()
        now_str = datetime.now().isoformat()
        encrypted = encrypt_api_key(api_key.strip())

        if normalized not in users:
            users[normalized] = {
                "user_id": normalized,
                "email": normalized,
                "name": normalized.split("@")[0],
                "password_hash": "",
                "auth_provider": "guest",
                "api_key": encrypted,
                "created_at": now_str,
                "last_login": now_str,
            }
        else:
            users[normalized]["api_key"] = encrypted

        self._save(users)
        return self._sanitize_user(users[normalized])

    def _sanitize_user(self, user_dict: Dict[str, Any]) -> Dict[str, Any]:
        """Return safe user dict without password hash or plaintext API key."""
        raw_or_plain_key = decrypt_api_key(user_dict.get("api_key", ""))
        return {
            "user_id": user_dict.get("user_id") or user_dict.get("email"),
            "email": user_dict.get("email"),
            "name": user_dict.get("name", ""),
            "picture": user_dict.get("picture", ""),
            "auth_provider": user_dict.get("auth_provider", "password"),
            "has_api_key": bool(raw_or_plain_key),
            "masked_key": mask_api_key(raw_or_plain_key),
            "created_at": user_dict.get("created_at"),
            "last_login": user_dict.get("last_login"),
        }


user_store = UserStore()


def verify_google_id_token(credential: Optional[str]) -> Optional[Dict[str, Any]]:
    """Verify Google Sign-In ID token (JWT) using Google's tokeninfo endpoint."""
    if not credential or not isinstance(credential, str) or len(credential) < 20:
        return None
    try:
        query = urllib.parse.urlencode({"id_token": credential.strip()})
        url = f"https://oauth2.googleapis.com/tokeninfo?{query}"
        req = urllib.request.Request(url, method="GET")
        with urllib.request.urlopen(req, timeout=5.0) as resp:  # nosec B310 - strictly hardcoded https google endpoint
            if resp.status != 200:
                return None
            payload = json.loads(resp.read().decode("utf-8"))
        if str(payload.get("email_verified", "")).lower() != "true":
            return None
        if security_config.GOOGLE_CLIENT_ID and payload.get("aud") != security_config.GOOGLE_CLIENT_ID:
            return None
        return {
            "email": str(payload.get("email", "")).strip().lower(),
            "name": payload.get("name", ""),
            "picture": payload.get("picture", ""),
        }
    except Exception:
        return None


# -----------------------------------------------------------------------------
# Zero-Dependency HMAC-SHA256 Token Engine (JWT-Compatible)
# -----------------------------------------------------------------------------
def _b64_encode(data_bytes: bytes) -> str:
    return base64.urlsafe_b64encode(data_bytes).decode("utf-8").rstrip("=")


def _b64_decode(data_str: str) -> bytes:
    padding = "=" * (4 - (len(data_str) % 4)) if len(data_str) % 4 != 0 else ""
    return base64.urlsafe_b64decode((data_str + padding).encode("utf-8"))


def create_session_token(email: str, expires_days: int = 7) -> str:
    """Generate secure HMAC-SHA256 signed session token valid for 7 days."""
    normalized = email.strip().lower()
    header = {"alg": "HS256", "typ": "JWT"}
    exp_ts = int(time.time()) + (expires_days * 86400)
    payload = {
        "sub": normalized,
        "email": normalized,
        "iat": int(time.time()),
        "exp": exp_ts,
    }

    header_b64 = _b64_encode(json.dumps(header, separators=(",", ":")).encode("utf-8"))
    payload_b64 = _b64_encode(json.dumps(payload, separators=(",", ":")).encode("utf-8"))

    sign_target = f"{header_b64}.{payload_b64}".encode("utf-8")
    signature = hmac.new(Config.SECRET_KEY.encode("utf-8"), sign_target, hashlib.sha256).digest()
    sig_b64 = _b64_encode(signature)

    return f"{header_b64}.{payload_b64}.{sig_b64}"


def get_session_token_metadata(token: str) -> Optional[Dict[str, Any]]:
    """Validate session token and return email plus issued/expiry timestamps and remaining seconds."""
    if not token or not isinstance(token, str):
        return None

    parts = token.strip().split(".")
    if len(parts) != 3:
        return None

    header_b64, payload_b64, sig_b64 = parts
    try:
        header = json.loads(_b64_decode(header_b64).decode("utf-8"))
        if header.get("alg") != "HS256":
            return None

        sign_target = f"{header_b64}.{payload_b64}".encode("utf-8")
        expected_sig = hmac.new(Config.SECRET_KEY.encode("utf-8"), sign_target, hashlib.sha256).digest()
        provided_sig = _b64_decode(sig_b64)

        if not hmac.compare_digest(expected_sig, provided_sig):
            return None

        payload = json.loads(_b64_decode(payload_b64).decode("utf-8"))
        now = int(time.time())
        exp = int(payload.get("exp", 0) or 0)
        if now > exp:
            return None

        email = payload.get("email") or payload.get("sub")
        if not email:
            return None
        return {
            "email": email,
            "iat": int(payload.get("iat", now) or now),
            "exp": exp,
            "remaining_seconds": max(0, exp - now),
        }
    except Exception:
        return None


def decode_session_token(token: str) -> Optional[str]:
    """Validate and decode session token, returning the user email if valid."""
    meta = get_session_token_metadata(token)
    return meta["email"] if meta else None


def validate_groq_api_key(api_key: str) -> Dict[str, Any]:
    """Ping Groq API to verify key validity before saving."""
    clean_key = str(api_key).strip()
    if not clean_key:
        return {"valid": False, "message": "API key cannot be empty."}

    if not clean_key.startswith("gsk_"):
        return {"valid": False, "message": 'Invalid Groq API key format. Groq keys start with "gsk_"'}

    try:
        from groq import Groq

        client = Groq(api_key=clean_key)
        resp = client.chat.completions.create(
            messages=[{"role": "user", "content": "ping"}],
            model="openai/gpt-oss-20b",
            max_tokens=2,
        )
        if resp and resp.choices:
            return {"valid": True, "message": "API Key verified successfully!"}
        return {"valid": False, "message": "Groq returned empty response."}
    except Exception as e:
        err_msg = str(e)
        if "401" in err_msg or "invalid_api_key" in err_msg.lower():
            return {"valid": False, "message": "Invalid API Key. Please check your key at console.groq.com"}
        elif "429" in err_msg or "rate_limit" in err_msg.lower():
            return {"valid": True, "message": "API Key valid (currently rate limited on free tier)."}
        return {"valid": False, "message": "Groq verification failed. Please confirm your API key is valid."}


def mask_api_key(api_key: Optional[str]) -> str:
    if not api_key:
        return ""
    k = api_key.strip()
    if len(k) <= 8:
        return "***"
    return f"{k[:4]}...{k[-4:]}"


def get_current_user_optional(authorization: Optional[str] = Header(None)) -> Optional[Dict[str, Any]]:
    if not authorization:
        return None

    token = authorization.replace("Bearer ", "").strip() if "Bearer " in authorization else authorization.strip()
    email = decode_session_token(token)
    if not email:
        audit_logger.log_event(
            event_type="auth_token_invalid",
            outcome="denied",
            severity="medium",
        )
        return None

    user = user_store.get_user(email)
    if user:
        return user_store._sanitize_user(user)
    return None


def get_current_user(authorization: Optional[str] = Header(None)) -> Dict[str, Any]:
    user = get_current_user_optional(authorization)
    if not user:
        raise HTTPException(
            status_code=401,
            detail="Session expired or authentication required. Please sign in.",
        )
    return user


def resolve_client_ip(request: Optional[Request]) -> str:
    """Resolve real client IP behind Vercel / Render proxies."""
    if not request:
        return "unknown_client"
    xff = request.headers.get("x-forwarded-for", "")
    if xff:
        first_ip = xff.split(",")[0].strip()
        if first_ip:
            return first_ip
    x_real = request.headers.get("x-real-ip", "").strip()
    if x_real:
        return x_real
    return request.client.host if request.client else "unknown_client"


def resolve_guest_request_context(request: Optional[Request], max_free_ops: int = 12) -> tuple[str, Optional[str], int]:
    """Extract client IP key, optional sanitized browser guest ID key, and bounded client used hint."""
    client_ip = resolve_client_ip(request)
    ip_key = f"guest_{client_ip}"
    gid_key: Optional[str] = None
    used_hint = 0
    if request:
        raw_gid = (request.headers.get("x-guest-id") or "").strip()
        if raw_gid and re.match(r"^[A-Za-z0-9_-]{8,64}$", raw_gid):
            gid_key = f"guest_bid_{raw_gid}"
        raw_hint = (request.headers.get("x-guest-used") or "").strip()
        if raw_hint.isdigit():
            used_hint = max(0, min(int(raw_hint), max_free_ops))
    return ip_key, gid_key, used_hint


class GuestQuotaTracker:
    """
    Tracks daily usage per guest session/client IP (12 free trial operations),
    syncs with persisted storage across warm container restarts, and records
    upstream Groq developer API key exhaustion cleanly so guests see real-time 0 left.
    """

    def __init__(
        self,
        max_free_ops: int = 12,
        max_global_daily_ops: Optional[int] = None,
        storage_path: Optional[Path] = None,
    ):
        self.max_free_ops = max_free_ops
        self.max_global_daily_ops = (
            max_global_daily_ops
            if max_global_daily_ops is not None
            else int(os.getenv("MAX_GUEST_DAILY_GLOBAL_OPS", "180"))
        )
        self._storage_path = Path(storage_path) if storage_path else None
        self._usage: Dict[str, Dict[str, Any]] = {}
        today_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        self._global_usage: Dict[str, Any] = {"date": today_str, "count": 0}
        self._dev_key_exhausted_until: float = 0.0
        self._dev_key_exhausted_is_daily: bool = False
        self._dev_key_exhausted_date: str = ""
        self._dev_key_exhausted_reason: str = ""
        self._lock = threading.Lock()
        self._load_state()

    @staticmethod
    def _today_utc() -> str:
        return datetime.now(timezone.utc).strftime("%Y-%m-%d")

    @staticmethod
    def _seconds_until_next_utc_day() -> int:
        now = datetime.now(timezone.utc)
        tomorrow = (now + timedelta(days=1)).replace(hour=0, minute=0, second=5, microsecond=0)
        return max(60, int((tomorrow - now).total_seconds()))

    def _load_state(self) -> None:
        if not self._storage_path or not self._storage_path.exists():
            return
        try:
            with open(self._storage_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            today_str = self._today_utc()
            if isinstance(data, dict):
                g_usage = data.get("global_usage", {})
                if isinstance(g_usage, dict) and g_usage.get("date") == today_str:
                    self._global_usage = {"date": today_str, "count": int(g_usage.get("count", 0) or 0)}
                raw_usage = data.get("usage", {})
                if isinstance(raw_usage, dict):
                    self._usage = {
                        k: {"date": today_str, "count": int(v.get("count", 0) or 0)}
                        for k, v in raw_usage.items()
                        if isinstance(v, dict) and v.get("date") == today_str
                    }
                self._dev_key_exhausted_until = float(data.get("dev_key_exhausted_until", 0.0) or 0.0)
                self._dev_key_exhausted_is_daily = bool(data.get("dev_key_exhausted_is_daily", False))
                self._dev_key_exhausted_date = str(data.get("dev_key_exhausted_date", "") or "")
                self._dev_key_exhausted_reason = str(data.get("dev_key_exhausted_reason", "") or "")
        except Exception:
            pass

    def _save_state(self) -> None:
        if not self._storage_path:
            return
        try:
            self._storage_path.parent.mkdir(parents=True, exist_ok=True)
            today_str = self._today_utc()
            pruned_usage = {
                k: v for k, v in self._usage.items() if isinstance(v, dict) and v.get("date") == today_str
            }
            payload = {
                "global_usage": self._global_usage,
                "usage": pruned_usage,
                "dev_key_exhausted_until": self._dev_key_exhausted_until,
                "dev_key_exhausted_is_daily": self._dev_key_exhausted_is_daily,
                "dev_key_exhausted_date": self._dev_key_exhausted_date,
                "dev_key_exhausted_reason": self._dev_key_exhausted_reason,
            }
            tmp_path = self._storage_path.with_suffix(".tmp")
            with open(tmp_path, "w", encoding="utf-8") as f:
                json.dump(payload, f)
            os.replace(tmp_path, self._storage_path)
        except Exception:
            pass

    def _active_dev_exhaustion(self, today_str: str) -> tuple[bool, bool, int, str]:
        now = time.time()
        if self._dev_key_exhausted_until > now:
            if self._dev_key_exhausted_is_daily and self._dev_key_exhausted_date and self._dev_key_exhausted_date != today_str:
                self._dev_key_exhausted_until = 0.0
                self._dev_key_exhausted_is_daily = False
                return False, False, 0, ""
            return (
                True,
                self._dev_key_exhausted_is_daily,
                max(1, int(self._dev_key_exhausted_until - now)),
                self._dev_key_exhausted_reason,
            )
        return False, False, 0, ""

    def mark_developer_key_exhausted(
        self,
        is_daily_limit: bool = True,
        retry_after_seconds: Optional[float] = None,
        reason: str = "",
    ) -> None:
        """Record upstream Groq limit exhaustion on the shared developer key."""
        today_str = self._today_utc()
        if is_daily_limit:
            cooldown = int(retry_after_seconds) if (retry_after_seconds and retry_after_seconds > 60) else self._seconds_until_next_utc_day()
        else:
            cooldown = int(max(30, min(retry_after_seconds or 60, 600)))

        with self._lock:
            self._dev_key_exhausted_until = time.time() + cooldown
            self._dev_key_exhausted_is_daily = bool(is_daily_limit)
            self._dev_key_exhausted_date = today_str
            self._dev_key_exhausted_reason = (reason or "").strip()[:300]
            self._save_state()

    def get_status(
        self,
        client_id: str,
        extra_client_id: Optional[str] = None,
        used_hint: int = 0,
    ) -> Dict[str, Any]:
        today_str = self._today_utc()
        with self._lock:
            rec1 = self._usage.get(client_id, {"date": today_str, "count": 0})
            c1 = rec1["count"] if rec1.get("date") == today_str else 0
            c2 = 0
            if extra_client_id:
                rec2 = self._usage.get(extra_client_id, {"date": today_str, "count": 0})
                c2 = rec2["count"] if rec2.get("date") == today_str else 0
            hint = max(0, min(int(used_hint or 0), self.max_free_ops))
            user_count = max(c1, c2, hint)
            if hint > c1:
                self._usage[client_id] = {"date": today_str, "count": user_count}
                if extra_client_id:
                    self._usage[extra_client_id] = {"date": today_str, "count": user_count}
                self._save_state()

            g_count = self._global_usage["count"] if self._global_usage.get("date") == today_str else 0
            dev_ex, is_daily, retry_sec, ex_reason = self._active_dev_exhaustion(today_str)

        user_remaining = max(0, self.max_free_ops - user_count)
        global_remaining = max(0, self.max_global_daily_ops - g_count)
        effective_remaining = 0 if dev_ex else min(user_remaining, global_remaining)
        return {
            "used": user_count,
            "remaining": effective_remaining,
            "max": self.max_free_ops,
            "global_remaining": 0 if dev_ex else global_remaining,
            "dev_key_exhausted": dev_ex,
            "is_daily_limit": is_daily,
            "retry_after_seconds": retry_sec,
            "exhausted_reason": ex_reason,
            "date": today_str,
        }

    def check_and_increment(
        self,
        client_id: str,
        extra_client_id: Optional[str] = None,
        used_hint: int = 0,
    ) -> Dict[str, Any]:
        today_str = self._today_utc()
        with self._lock:
            if self._global_usage.get("date") != today_str:
                self._global_usage = {"date": today_str, "count": 0}

            dev_ex, is_daily, retry_sec, ex_reason = self._active_dev_exhaustion(today_str)

            rec1 = self._usage.get(client_id, {"date": today_str, "count": 0})
            c1 = rec1["count"] if rec1.get("date") == today_str else 0
            c2 = 0
            if extra_client_id:
                rec2 = self._usage.get(extra_client_id, {"date": today_str, "count": 0})
                c2 = rec2["count"] if rec2.get("date") == today_str else 0
            hint = max(0, min(int(used_hint or 0), self.max_free_ops))
            current_count = max(c1, c2, hint)

            if dev_ex:
                return {
                    "allowed": False,
                    "reason": "dev_key_daily_exhausted" if is_daily else "dev_key_rate_limited",
                    "used": current_count,
                    "remaining": 0,
                    "max": self.max_free_ops,
                    "dev_key_exhausted": True,
                    "is_daily_limit": is_daily,
                    "retry_after_seconds": retry_sec,
                    "exhausted_reason": ex_reason,
                }

            if self._global_usage["count"] >= self.max_global_daily_ops:
                return {
                    "allowed": False,
                    "reason": "global_pool_exhausted",
                    "used": current_count,
                    "remaining": 0,
                    "max": self.max_free_ops,
                    "dev_key_exhausted": False,
                    "is_daily_limit": True,
                    "retry_after_seconds": self._seconds_until_next_utc_day(),
                }

            if current_count >= self.max_free_ops:
                self._usage[client_id] = {"date": today_str, "count": current_count}
                if extra_client_id:
                    self._usage[extra_client_id] = {"date": today_str, "count": current_count}
                self._save_state()
                return {
                    "allowed": False,
                    "reason": "user_trial_exhausted",
                    "used": current_count,
                    "remaining": 0,
                    "max": self.max_free_ops,
                    "dev_key_exhausted": False,
                    "is_daily_limit": True,
                    "retry_after_seconds": self._seconds_until_next_utc_day(),
                }

            new_count = current_count + 1
            self._usage[client_id] = {"date": today_str, "count": new_count}
            if extra_client_id:
                self._usage[extra_client_id] = {"date": today_str, "count": new_count}
            self._global_usage["count"] += 1
            self._save_state()
            user_rem = max(0, self.max_free_ops - new_count)
            global_rem = max(0, self.max_global_daily_ops - self._global_usage["count"])
            return {
                "allowed": True,
                "reason": "",
                "used": new_count,
                "remaining": min(user_rem, global_rem),
                "max": self.max_free_ops,
                "dev_key_exhausted": False,
                "is_daily_limit": False,
                "retry_after_seconds": 0,
            }


guest_quota = GuestQuotaTracker(
    max_free_ops=12,
    storage_path=Path(Config.DATA_DIR) / "guest_quota.json",
)


def get_user_llm_key(request: Request, authorization: Optional[str] = Header(None)) -> Optional[str]:
    """
    Retrieve API key for active user.
    - If user has configured their own Groq API key: returns their decrypted personal key (unlimited).
    - If user is in Guest mode or has not configured a key: allows up to 12 free trial operations per day
      using the backend developer preview key (GROQ_API_KEY / DEVELOPER_GROQ_API_KEY).
    """
    user_data = get_current_user_optional(authorization)
    if user_data:
        full_user = user_store.get_user(user_data["email"])
        if full_user and full_user.get("api_key") and full_user["api_key"].strip():
            return full_user["api_key"].strip()

    developer_key = (
        Config.GROQ_API_KEY
        or os.getenv("GROQ_API_KEY", "").strip()
        or os.getenv("DEVELOPER_GROQ_API_KEY", "").strip()
    )
    if not developer_key:
        raise HTTPException(
            status_code=400,
            detail=(
                "Developer preview key (GROQ_API_KEY) is not configured on the backend server yet. "
                "Please sign in with your email/Gmail and add your personal Groq API key, or configure GROQ_API_KEY in Vercel Environment Variables."
            ),
        )

    # Guest or logged-in user without personal key: check 12-trial & shared daily budget
    ip_key, gid_key, used_hint = resolve_guest_request_context(request, max_free_ops=guest_quota.max_free_ops)
    client_id = user_data["email"] if user_data else ip_key
    extra_id = None if user_data else gid_key

    quota_res = guest_quota.check_and_increment(client_id, extra_client_id=extra_id, used_hint=0 if user_data else used_hint)
    if not quota_res["allowed"]:
        reason = quota_res.get("reason", "")
        audit_logger.log_event(
            event_type="guest_quota_exceeded",
            outcome="blocked",
            severity="low",
            user_id=user_data["email"] if user_data else "guest",
            details={"reason": reason},
        )
        if reason in ("dev_key_daily_exhausted", "global_pool_exhausted"):
            detail_msg = (
                "Today's free Groq API preview limit has been reached. "
                "Please sign in with your email/Gmail and add your own free Groq API key (from console.groq.com) for unlimited analysis, or try the free preview again tomorrow!"
            )
        elif reason == "dev_key_rate_limited":
            wait_s = int(quota_res.get("retry_after_seconds") or 60)
            detail_msg = (
                f"The shared free preview API is temporarily busy (rate limit). Please wait ~{wait_s}s and retry, "
                "or sign in and add your own free Groq API key!"
            )
        else:
            detail_msg = (
                "You have used your 12 free guest preview operations for today using the developer API key. "
                "Please sign in or register with your email/Gmail and add your own free Groq API key, or come back tomorrow for a fresh free preview!"
            )
        raise HTTPException(
            status_code=429,
            detail=detail_msg,
            headers={
                "X-Dev-Key-Exhausted": "true" if quota_res.get("dev_key_exhausted") else "false",
                "X-Quota-Reason": reason,
            },
        )

    return developer_key
