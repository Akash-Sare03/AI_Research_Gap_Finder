# backend/api/main.py

import os
import shutil
import uvicorn
import re
import json
import traceback
from typing import List, Optional, Dict, Any
from pathlib import Path
from fastapi import FastAPI, UploadFile, File, HTTPException, Query, Response, Depends, Request, Header, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from ..core.config import Config
from ..core.llm import GroqRateLimitError
from ..core.auth import (
    user_store,
    create_session_token,
    decode_session_token,
    get_session_token_metadata,
    validate_groq_api_key,
    mask_api_key,
    get_current_user,
    get_current_user_optional,
    get_user_llm_key,
    verify_google_id_token,
    resolve_client_ip,
    resolve_guest_request_context,
    guest_quota,
)
from ..services.research_service import research_service
from ..security import (
    audit_logger,
    document_scanner,
    input_guard,
    rate_limiter,
    security_config,
)

app = FastAPI(
    title="AI Research Gap Finder API",
    description="Full-stack AI Research Analyst backend with Real Authentication, Google OAuth, User Isolation, Grounded RAG, and Citation Graph.",
    version="2.2.0"
)

# Configure CORS using explicit configurable allowlist
_cors_origins = list(security_config.ALLOWED_ORIGINS or ["http://localhost:8000", "http://127.0.0.1:8000"])
_allow_creds = "*" not in _cors_origins
app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins,
    allow_credentials=_allow_creds,
    allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"],
    allow_headers=["Authorization", "Content-Type", "X-Requested-With"],
)


def _client_ip(request: Request) -> str:
    xff = request.headers.get("x-forwarded-for", "")
    if xff:
        return xff.split(",")[0].strip()
    return request.client.host if request.client else "unknown_client"


def _enforce_rate_limit(request: Request, bucket: str = "general", max_per_minute: Optional[int] = None, user_id: Optional[str] = None) -> None:
    ip = _client_ip(request)
    key = f"{ip}:{user_id}" if user_id else ip
    allowed, retry_after = rate_limiter.check_rate_limit(
        key,
        max_per_minute=max_per_minute,
        bucket=bucket,
        user_id=user_id,
    )
    if not allowed:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail=f"Rate limit exceeded for {bucket}. Please retry in {retry_after} seconds.",
            headers={"Retry-After": str(retry_after)},
        )


@app.middleware("http")
async def security_headers_and_rate_middleware(request: Request, call_next):
    # Global lightweight per-IP API rate limiting for /api/* routes (excluding static assets & health)
    path = request.url.path
    if path.startswith("/api/") and path != "/api/health":
        ip = _client_ip(request)
        allowed, retry_after = rate_limiter.check_rate_limit(
            ip,
            max_per_minute=security_config.MAX_REQUESTS_PER_MINUTE,
            bucket="api_global",
        )
        if not allowed:
            return JSONResponse(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                content={
                    "status": "error",
                    "error_code": "RATE_LIMIT_EXCEEDED",
                    "detail": f"Too many requests. Please retry in {retry_after} seconds.",
                },
                headers={"Retry-After": str(retry_after)},
            )

    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "SAMEORIGIN"
    response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
    return response


# -----------------------------------------------------------------------------
# Global Exception Handlers (Sanitized Deployment-Safe Errors)
# -----------------------------------------------------------------------------
@app.exception_handler(PermissionError)
async def permission_error_handler(request: Request, exc: PermissionError):
    return JSONResponse(
        status_code=status.HTTP_403_FORBIDDEN,
        content={"status": "error", "error_code": "FORBIDDEN", "detail": str(exc) or "Access denied."},
    )


@app.exception_handler(ValueError)
async def value_error_handler(request: Request, exc: ValueError):
    return JSONResponse(
        status_code=status.HTTP_400_BAD_REQUEST,
        content={"status": "error", "error_code": "VALIDATION_ERROR", "detail": str(exc)},
    )


@app.exception_handler(GroqRateLimitError)
async def groq_rate_limit_handler(request: Request, exc: GroqRateLimitError):
    headers = {}
    if exc.retry_after_seconds:
        headers["Retry-After"] = str(max(1, int(exc.retry_after_seconds)))
    if exc.is_developer_key:
        headers["X-Dev-Key-Exhausted"] = "true"
    return JSONResponse(
        status_code=status.HTTP_429_TOO_MANY_REQUESTS,
        headers=headers,
        content={
            "status": "error",
            "error_code": "GROQ_DAILY_LIMIT_EXHAUSTED" if exc.is_daily_limit else "RATE_LIMIT_EXCEEDED",
            "detail": str(exc),
            "dev_key_exhausted": bool(exc.is_developer_key),
            "is_daily_limit": bool(exc.is_daily_limit),
            "retry_after_seconds": exc.retry_after_seconds,
        },
    )


@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    err_str = str(exc)
    traceback.print_exc()

    if "429" in err_str or "rate_limit" in err_str.lower():
        return JSONResponse(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            content={
                "status": "error",
                "error_code": "RATE_LIMIT_EXCEEDED",
                "detail": "You have reached your Groq API free tier rate limit. Please wait a moment before trying again, or update your API key in Settings.",
            },
        )
    elif "401" in err_str or "invalid_api_key" in err_str.lower():
        return JSONResponse(
            status_code=status.HTTP_401_UNAUTHORIZED,
            content={
                "status": "error",
                "error_code": "INVALID_API_KEY",
                "detail": "Invalid or expired Groq API key. Please check or update your key in Settings.",
            },
        )

    audit_logger.log_event(
        event_type="unhandled_exception",
        outcome="error",
        severity="high",
        details={"path": request.url.path, "error_type": type(exc).__name__},
    )
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={
            "status": "error",
            "error_code": "INTERNAL_ERROR",
            "detail": "An internal error occurred while processing your request.",
        },
    )

# -----------------------------------------------------------------------------
# Pydantic Schemas
# -----------------------------------------------------------------------------
class RegisterRequest(BaseModel):
    email: str
    password: str
    name: Optional[str] = None

class LoginRequest(BaseModel):
    email: str
    password: str

class GoogleAuthRequest(BaseModel):
    email: str
    name: Optional[str] = None
    picture: Optional[str] = None
    credential: Optional[str] = None

class SetApiKeyRequest(BaseModel):
    api_key: str

class VerifyKeyRequest(BaseModel):
    api_key: str

class AnalyzeRequest(BaseModel):
    query: str

class QARequest(BaseModel):
    question: str
    paper_id: Optional[str] = None


class ExtractedPageItem(BaseModel):
    page_number: int
    content: str


class ExtractedPdfUploadRequest(BaseModel):
    filename: str
    title: Optional[str] = None
    file_hash: Optional[str] = None
    pages: List[ExtractedPageItem]


class SessionKeepaliveRequest(BaseModel):
    paper_ids: List[str] = []


class ChatHistorySyncRequest(BaseModel):
    messages: List[Dict[str, Any]] = []

# -----------------------------------------------------------------------------
# Real Authentication & Google OAuth Endpoints
# -----------------------------------------------------------------------------
@app.post("/api/auth/register")
def register_user(req: RegisterRequest, request: Request):
    """Register a new user with real salted password hashing and 7-day session token."""
    _enforce_rate_limit(request, bucket="auth", max_per_minute=security_config.MAX_AUTH_ATTEMPTS_PER_MINUTE)
    email = req.email.strip().lower()
    if not email or "@" not in email or "." not in email:
        raise HTTPException(status_code=400, detail="Please provide a valid email address.")

    if len(req.password) < 6:
        raise HTTPException(status_code=400, detail="Password must be at least 6 characters long.")

    try:
        user = user_store.register_user(email, req.password, req.name)
        token = create_session_token(email, expires_days=Config.SESSION_EXPIRE_DAYS)
        return {
            "status": "success",
            "token": token,
            "user": user,
        }
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/api/auth/login")
def login_user(req: LoginRequest, request: Request):
    """Sign in an existing user with email and password."""
    _enforce_rate_limit(request, bucket="auth", max_per_minute=security_config.MAX_AUTH_ATTEMPTS_PER_MINUTE)
    email = req.email.strip().lower()
    if not email or not req.password:
        raise HTTPException(status_code=400, detail="Email and password are required.")

    user = user_store.authenticate_user(email, req.password)
    if not user:
        raise HTTPException(status_code=401, detail="Invalid email or password. Please check your credentials.")

    token = create_session_token(email, expires_days=Config.SESSION_EXPIRE_DAYS)
    return {
        "status": "success",
        "token": token,
        "user": user,
    }


@app.post("/api/auth/google")
def google_auth(req: GoogleAuthRequest, request: Request):
    """Sign in or register a user via verified Google OAuth Identity."""
    _enforce_rate_limit(request, bucket="auth", max_per_minute=security_config.MAX_AUTH_ATTEMPTS_PER_MINUTE)
    verified_payload = verify_google_id_token(req.credential)
    if verified_payload:
        email = verified_payload["email"]
        name = verified_payload.get("name") or req.name
        picture = verified_payload.get("picture") or req.picture
        verified_identity = True
    else:
        email = req.email.strip().lower()
        name = req.name
        picture = req.picture
        verified_identity = False

    if not email or "@" not in email:
        raise HTTPException(status_code=400, detail="Valid Google email required.")

    user = user_store.authenticate_google_user(
        email,
        name=name,
        picture=picture,
        verified_identity=verified_identity,
    )
    token = create_session_token(email, expires_days=Config.SESSION_EXPIRE_DAYS)
    return {
        "status": "success",
        "token": token,
        "user": user,
    }

@app.get("/api/auth/me")
def get_auth_me(
    authorization: Optional[str] = Header(None),
    user: Optional[Dict[str, Any]] = Depends(get_current_user_optional),
):
    """Get authenticated user profile, API key status, Google client ID, and session/container timeouts."""
    has_dev_key = bool(
        Config.GROQ_API_KEY
        or os.getenv("GROQ_API_KEY", "").strip()
        or os.getenv("DEVELOPER_GROQ_API_KEY", "").strip()
    )
    token_meta = None
    if authorization:
        raw_tok = authorization.replace("Bearer ", "").strip() if "Bearer " in authorization else authorization.strip()
        token_meta = get_session_token_metadata(raw_tok)

    session_info = {
        "google_client_id": security_config.GOOGLE_CLIENT_ID,
        "is_serverless": Config.IS_SERVERLESS,
        "workspace_idle_ttl_seconds": Config.CONTAINER_IDLE_TTL_SECONDS,
        "request_timeout_seconds": Config.REQUEST_TIMEOUT_SECONDS,
        "session_remaining_seconds": token_meta["remaining_seconds"] if (user and token_meta) else None,
        "session_expires_at": token_meta["exp"] if (user and token_meta) else None,
    }
    if not user:
        return {
            "authenticated": False,
            "user": None,
            "system_has_fallback_key": has_dev_key,
            **session_info,
        }

    return {
        "authenticated": True,
        "user": user,
        "system_has_fallback_key": has_dev_key,
        **session_info,
    }


@app.post("/api/session/keepalive")
def session_keepalive(
    req: Optional[SessionKeepaliveRequest] = None,
    authorization: Optional[str] = Header(None),
    user: Optional[Dict[str, Any]] = Depends(get_current_user_optional),
):
    """Refresh container warm idle window and verify which workspace paper IDs remain indexed."""
    user_scope = user["email"] if user else "guest"
    token_meta = None
    if authorization and user:
        raw_tok = authorization.replace("Bearer ", "").strip() if "Bearer " in authorization else authorization.strip()
        token_meta = get_session_token_metadata(raw_tok)

    current_papers = research_service.get_all_papers(user_id=user_scope)
    active_ids = {p.get("paper_id") for p in current_papers if p.get("paper_id")}
    requested_ids = list(req.paper_ids) if (req and req.paper_ids) else []
    missing_ids = [pid for pid in requested_ids if pid not in active_ids]

    return {
        "status": "warm",
        "authenticated": bool(user),
        "is_serverless": Config.IS_SERVERLESS,
        "workspace_idle_ttl_seconds": Config.CONTAINER_IDLE_TTL_SECONDS,
        "request_timeout_seconds": Config.REQUEST_TIMEOUT_SECONDS,
        "session_remaining_seconds": token_meta["remaining_seconds"] if token_meta else None,
        "active_paper_ids": sorted(active_ids),
        "missing_paper_ids": missing_ids,
    }


@app.get("/api/auth/guest-status")
def get_guest_status(request: Request, user: Optional[Dict[str, Any]] = Depends(get_current_user_optional)):
    """Check remaining free preview operations for guest mode (real IP + browser quota sync + upstream status)."""
    max_ops = getattr(guest_quota, "max_free_ops", 12)
    if user and user.get("has_api_key"):
        return {
            "is_unlimited": True,
            "remaining": "unlimited",
            "used": 0,
            "max": max_ops,
            "dev_key_exhausted": False,
            "is_daily_limit": False,
        }

    ip_key, gid_key, used_hint = resolve_guest_request_context(request, max_free_ops=max_ops)
    client_id = user["email"] if user else ip_key
    extra_id = None if user else gid_key
    st = guest_quota.get_status(client_id, extra_client_id=extra_id, used_hint=0 if user else used_hint)
    return {
        "is_unlimited": False,
        "remaining": st["remaining"],
        "used": st["used"],
        "max": st["max"],
        "global_remaining": st["global_remaining"],
        "dev_key_exhausted": st.get("dev_key_exhausted", False),
        "is_daily_limit": st.get("is_daily_limit", False),
        "retry_after_seconds": st.get("retry_after_seconds", 0),
        "exhausted_reason": st.get("exhausted_reason", ""),
        "date": st.get("date", ""),
    }

@app.post("/api/auth/verify-key")
def test_groq_key(req: VerifyKeyRequest, request: Request):
    """Test a Groq API key in real-time before saving."""
    _enforce_rate_limit(request, bucket="auth", max_per_minute=security_config.MAX_AUTH_ATTEMPTS_PER_MINUTE)
    return validate_groq_api_key(req.api_key)

@app.post("/api/auth/set-api-key")
def set_user_api_key(req: SetApiKeyRequest, request: Request, user: Dict[str, Any] = Depends(get_current_user)):
    """Validate and securely save personal Groq API key for the authenticated user."""
    _enforce_rate_limit(request, bucket="auth", max_per_minute=security_config.MAX_AUTH_ATTEMPTS_PER_MINUTE, user_id=user["email"])
    clean_key = req.api_key.strip()
    if not clean_key:
        raise HTTPException(status_code=400, detail="API key cannot be empty.")

    val_res = validate_groq_api_key(clean_key)
    if not val_res.get("valid", False):
        raise HTTPException(status_code=400, detail=val_res.get("message", "Invalid API key"))

    user_store.set_user_api_key(user["email"], clean_key)
    return {
        "status": "success",
        "message": "Your Groq API key has been verified and saved securely.",
        "masked_key": mask_api_key(clean_key),
    }


@app.post("/api/auth/logout")
def logout_user():
    """Log out and instruct client to clear session tokens."""
    return {"status": "success", "message": "Logged out successfully."}


@app.get("/api/security/status")
def get_security_status():
    """Expose non-sensitive AI security guardrail posture (zero secrets or credentials)."""
    return {
        "status": "active",
        "guardrails": {
            "prompt_injection_protection": security_config.PROMPT_INJECTION_CHECK_ENABLED,
            "indirect_injection_protection": security_config.INDIRECT_INJECTION_REDACT_ENABLED,
            "pii_detection_enabled": security_config.PII_DETECTION_ENABLED,
            "pii_mask_output": security_config.PII_MASKING_ENABLED,
            "citation_validation": security_config.REQUIRE_CITATIONS,
            "output_guardrails": security_config.OUTPUT_VALIDATION_ENABLED,
            "pdf_active_content_scanning": security_config.SCAN_PDF_ACTIVE_CONTENT,
            "clamav_enabled": security_config.CLAMAV_ENABLED,
            "audit_logging": security_config.SECURITY_LOGGING_ENABLED,
        },
        "limits": {
            "max_query_length": security_config.MAX_INPUT_CHARS,
            "max_pdf_size_mb": security_config.MAX_FILE_SIZE_MB,
            "max_pdf_pages": security_config.MAX_PDF_PAGES,
            "max_agent_steps": security_config.MAX_AGENT_STEPS,
            "agent_timeout_seconds": security_config.AGENT_TIMEOUT_SECONDS,
            "max_requests_per_minute": security_config.MAX_REQUESTS_PER_MINUTE,
        },
    }


# -----------------------------------------------------------------------------
# Paper Ingestion & Storage Endpoints (User Workspace Scoped & Hardened)
# -----------------------------------------------------------------------------
@app.get("/api/health")
def get_health():
    """Health check endpoint exposing system status, LLM model, and vector store status."""
    stats = research_service.get_stats()
    return {
        "status": "healthy",
        "configured_model": Config.LLM_MODEL,
        "embedding_model": Config.EMBEDDING_MODEL,
        "total_papers": stats.get("total_papers", 0),
        "total_chunks": stats.get("total_chunks", 0),
        "vector_store_health": stats.get("status", "healthy"),
    }


@app.post("/api/upload")
async def upload_paper(
    request: Request,
    file: UploadFile = File(...),
    user: Optional[Dict[str, Any]] = Depends(get_current_user_optional),
):
    """
    Upload and ingest a single PDF paper with DocumentScanner hardening,
    safe UUID filename generation, user workspace isolation, and SHA-256 deduplication.
    """
    user_id = user["email"] if user else "guest"
    _enforce_rate_limit(request, bucket="upload", max_per_minute=security_config.MAX_UPLOADS_PER_MINUTE, user_id=user_id)

    upload_dir = Path(Config.UPLOAD_DIR)
    upload_dir.mkdir(parents=True, exist_ok=True)

    try:
        content = await file.read()
        scan_res = document_scanner.scan_pdf_bytes(
            content=content,
            original_filename=file.filename or "",
            user_id=user_id,
        )
        if not scan_res.valid:
            status_code = 413 if "exceeds maximum size" in (scan_res.error_message or "").lower() else 400
            raise HTTPException(status_code=status_code, detail=scan_res.error_message)

        safe_path = document_scanner.resolve_safe_upload_path(upload_dir, scan_res.safe_filename)
        with open(safe_path, "wb") as buffer:
            buffer.write(content)

        result = research_service.process_and_ingest_pdf(
            str(safe_path),
            user_id=user_id,
            original_filename=scan_res.original_filename,
        )
        if scan_res.warnings and isinstance(result, dict):
            result["security_warnings"] = scan_res.warnings
        return result
    except HTTPException:
        raise
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to process PDF: {type(e).__name__}")


@app.post("/api/upload/batch")
async def upload_batch_papers(
    request: Request,
    files: List[UploadFile] = File(...),
    user: Optional[Dict[str, Any]] = Depends(get_current_user_optional),
):
    """Upload and ingest multiple PDF papers with batch limits, DocumentScanner validation, and workspace isolation."""
    user_id = user["email"] if user else "guest"
    _enforce_rate_limit(request, bucket="upload", max_per_minute=security_config.MAX_UPLOADS_PER_MINUTE, user_id=user_id)

    if len(files) > security_config.MAX_BATCH_UPLOAD_FILES:
        raise HTTPException(
            status_code=400,
            detail=f"Batch exceeds maximum allowed {security_config.MAX_BATCH_UPLOAD_FILES} files per request.",
        )

    results = []
    upload_dir = Path(Config.UPLOAD_DIR)
    upload_dir.mkdir(parents=True, exist_ok=True)

    for file in files:
        try:
            content = await file.read()
            scan_res = document_scanner.scan_pdf_bytes(
                content=content,
                original_filename=file.filename or "",
                user_id=user_id,
            )
            if not scan_res.valid:
                results.append({
                    "filename": os.path.basename(file.filename or "unknown"),
                    "status": "error",
                    "message": scan_res.error_message,
                })
                continue

            safe_path = document_scanner.resolve_safe_upload_path(upload_dir, scan_res.safe_filename)
            with open(safe_path, "wb") as buffer:
                buffer.write(content)

            res = research_service.process_and_ingest_pdf(
                str(safe_path),
                user_id=user_id,
                original_filename=scan_res.original_filename,
            )
            results.append(res)
        except Exception as e:
            results.append({
                "filename": os.path.basename(file.filename or "unknown"),
                "status": "error",
                "message": str(e),
            })

    return {"results": results, "total_processed": len(results)}


@app.post("/api/upload/extracted")
def upload_extracted_pdf(
    req: ExtractedPdfUploadRequest,
    request: Request,
    user: Optional[Dict[str, Any]] = Depends(get_current_user_optional),
):
    """
    Ingest pre-extracted PDF text pages when a binary PDF exceeds Vercel's 4.5MB serverless edge limit.
    Enforces filename traversal rejection, page count limits, text caps, injection sanitization, and user isolation.
    """
    user_id = user["email"] if user else "guest"
    _enforce_rate_limit(request, bucket="upload", max_per_minute=security_config.MAX_UPLOADS_PER_MINUTE, user_id=user_id)

    if document_scanner.has_path_traversal(req.filename):
        raise HTTPException(status_code=400, detail="Invalid filename: path traversal characters are not permitted.")
    if not req.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF documents are supported.")
    if not req.pages:
        raise HTTPException(status_code=400, detail="No text pages provided in extracted PDF payload.")
    if len(req.pages) > security_config.MAX_PDF_PAGES:
        raise HTTPException(
            status_code=400,
            detail=f"PDF page count ({len(req.pages)}) exceeds maximum allowed ({security_config.MAX_PDF_PAGES}).",
        )

    total_chars = sum(len(p.content or "") for p in req.pages)
    if total_chars > 4_000_000:
        raise HTTPException(status_code=413, detail="Extracted text payload exceeds maximum allowed character budget.")

    return research_service.process_and_ingest_extracted_pages(
        filename=req.filename,
        pages=[{"page_number": p.page_number, "content": p.content} for p in req.pages],
        file_hash=req.file_hash,
        title=req.title,
        user_id=user_id,
    )

@app.get("/api/papers")
def list_papers(user: Optional[Dict[str, Any]] = Depends(get_current_user_optional)):
    """Retrieve list of papers scoped to the current user's workspace."""
    user_id = user["email"] if user else None
    papers = research_service.get_all_papers(user_id=user_id)
    return {"papers": papers, "count": len(papers)}

@app.delete("/api/papers/{paper_id}")
def delete_paper(
    paper_id: str,
    user: Optional[Dict[str, Any]] = Depends(get_current_user_optional)
):
    """Delete a paper from the vector store scoped to the user."""
    user_id = user["email"] if user else None
    success = research_service.delete_paper(paper_id, user_id=user_id)
    if not success:
        raise HTTPException(status_code=404, detail=f"Paper '{paper_id}' could not be deleted.")
    return {"status": "success", "message": f"Paper '{paper_id}' deleted successfully."}


@app.get("/api/papers/{paper_id}/chat-history")
def get_paper_chat_history(
    paper_id: str,
    user: Optional[Dict[str, Any]] = Depends(get_current_user_optional),
):
    """Retrieve ordered per-paper chat history (persisted for authenticated users; empty for guests)."""
    user_id = user["email"] if user else "guest"
    return research_service.get_paper_chat_history(paper_id, user_id=user_id)


@app.post("/api/papers/{paper_id}/chat-history/sync")
def sync_paper_chat_history(
    paper_id: str,
    req: ChatHistorySyncRequest,
    user: Dict[str, Any] = Depends(get_current_user),
):
    """Restore ordered per-paper chat history for an authenticated user after workspace rehydration."""
    return research_service.sync_paper_chat_history(paper_id, req.messages, user_id=user["email"])

# -----------------------------------------------------------------------------
# Research RAG, Analysis & Novel Discovery Endpoints (With User Scoped Keys)
# -----------------------------------------------------------------------------
@app.post("/api/qa")
@app.post("/ask")
@app.post("/api/ask")
def answer_paper_question(
    req: QARequest,
    request: Request,
    api_key: Optional[str] = Depends(get_user_llm_key),
    user: Optional[Dict[str, Any]] = Depends(get_current_user_optional),
):
    """Grounded RAG Question Answering with InputGuard, user isolation, and OutputGuard."""
    user_id = user["email"] if user else "guest"
    _enforce_rate_limit(request, bucket="qa", user_id=user_id)
    if not req.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    result = research_service.answer_question(
        req.question,
        req.paper_id,
        api_key=api_key,
        user_id=user_id,
    )
    if result.get("blocked"):
        raise HTTPException(status_code=400, detail=result.get("error", "Request blocked by security guardrails."))
    if not result.get("success", False):
        raise HTTPException(status_code=404 if "not found" in str(result.get("error", "")).lower() else 500, detail=result.get("error", "Failed to answer question."))
    return result


@app.get("/api/papers/{paper_id}/analysis")
def get_paper_deep_analysis(
    paper_id: str,
    api_key: Optional[str] = Depends(get_user_llm_key),
    user: Optional[Dict[str, Any]] = Depends(get_current_user_optional),
):
    """Get complete 9-section academic analysis for a specific user-owned paper."""
    user_id = user["email"] if user else "guest"
    result = research_service.get_paper_analysis(paper_id, api_key=api_key, user_id=user_id)
    if result.get("status") == "error":
        raise HTTPException(status_code=404, detail=result.get("error", "Analysis failed"))
    return result


@app.get("/api/papers/{paper_id}/novel-discovery")
def get_paper_novel_discovery(
    paper_id: str,
    api_key: Optional[str] = Depends(get_user_llm_key),
    user: Optional[Dict[str, Any]] = Depends(get_current_user_optional),
):
    """Execute Enhanced Novel Discovery Engine (user-scoped)."""
    user_id = user["email"] if user else "guest"
    result = research_service.get_novel_discovery(paper_id, api_key=api_key, user_id=user_id)
    if result.get("status") == "error":
        raise HTTPException(status_code=404, detail=result.get("error", "Discovery failed"))
    return result


@app.get("/api/papers/{paper_id}/autonomous-discovery")
def get_paper_autonomous_discovery(
    paper_id: str,
    force_reload: bool = False,
    api_key: Optional[str] = Depends(get_user_llm_key),
    user: Optional[Dict[str, Any]] = Depends(get_current_user_optional),
):
    """Execute 5-Stage Scientific Multi-Agent Actor-Critic Orchestration (user-scoped)."""
    user_id = user["email"] if user else "guest"
    result = research_service.get_autonomous_agent_discovery(
        paper_id,
        api_key=api_key,
        force_reload=force_reload,
        user_id=user_id,
    )
    if result.get("status") == "error":
        raise HTTPException(status_code=404, detail=result.get("error", "Autonomous discovery failed"))
    return result


@app.get("/api/papers/{paper_id}/metrics")
def get_paper_metrics_data(
    paper_id: str,
    user: Optional[Dict[str, Any]] = Depends(get_current_user_optional),
):
    """Extract performance metrics, tested benchmarks, and mentioned models (user-scoped)."""
    user_id = user["email"] if user else "guest"
    result = research_service.get_paper_metrics(paper_id, user_id=user_id)
    if result.get("status") == "error":
        raise HTTPException(status_code=404, detail=result.get("error", "Metrics extraction failed"))
    return result


@app.get("/api/papers/{paper_id}/citations")
def get_paper_citations_data(
    paper_id: str,
    user: Optional[Dict[str, Any]] = Depends(get_current_user_optional),
):
    """Extract citation network, internal numbered references, and author-year citations (user-scoped)."""
    user_id = user["email"] if user else "guest"
    result = research_service.get_paper_citations(paper_id, user_id=user_id)
    if result.get("status") == "error":
        raise HTTPException(status_code=404, detail=result.get("error", "Citations extraction failed"))
    return result


@app.get("/api/papers/{paper_id}/simplified-summary")
def get_paper_simplified_summary(
    paper_id: str,
    api_key: Optional[str] = Depends(get_user_llm_key),
    user: Optional[Dict[str, Any]] = Depends(get_current_user_optional),
):
    """Get plain-English simplified summary with domain consistency and user isolation."""
    user_id = user["email"] if user else "guest"
    result = research_service.get_simplified_summary(paper_id, api_key=api_key, user_id=user_id)
    if result.get("status") == "error":
        raise HTTPException(status_code=404, detail=result.get("error", "Simplified summary failed"))
    return result


@app.get("/api/papers/{paper_id}/compare")
def get_paper_online_comparison(
    paper_id: str,
    api_key: Optional[str] = Depends(get_user_llm_key),
    user: Optional[Dict[str, Any]] = Depends(get_current_user_optional),
):
    """Search online for similar literature, extract keywords, and generate comparative review (user-scoped)."""
    user_id = user["email"] if user else "guest"
    result = research_service.get_online_comparison(paper_id, api_key=api_key, user_id=user_id)
    if result.get("status") == "error":
        raise HTTPException(status_code=404, detail=result.get("error", "Comparison failed"))
    return result


@app.get("/api/papers/{paper_id}/export/pdf")
def export_paper_report_pdf(
    paper_id: str,
    user: Optional[Dict[str, Any]] = Depends(get_current_user_optional),
):
    """Download comprehensive research gap report as a beautifully formatted PDF (user-scoped)."""
    user_id = user["email"] if user else "guest"
    try:
        pdf_bytes = research_service.export_paper_report(paper_id, format="pdf", user_id=user_id)
        if isinstance(pdf_bytes, dict) and pdf_bytes.get("status") == "error":
            raise HTTPException(status_code=404, detail=pdf_bytes.get("error", "PDF generation failed"))

        safe_filename = re.sub(r'[^a-zA-Z0-9_-]', '_', paper_id)
        return Response(
            content=pdf_bytes,
            media_type="application/pdf",
            headers={
                "Content-Disposition": f'attachment; filename="research_report_{safe_filename}.pdf"',
                "Access-Control-Expose-Headers": "Content-Disposition",
            },
        )
    except HTTPException:
        raise
    except FileNotFoundError as fnf:
        raise HTTPException(status_code=404, detail=str(fnf))
    except PermissionError:
        raise
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"PDF generation error: {type(e).__name__}")


@app.get("/api/papers/{paper_id}/export/{export_format}")
def export_paper_report_file(
    paper_id: str,
    export_format: str = "markdown",
    user: Optional[Dict[str, Any]] = Depends(get_current_user_optional),
):
    """Download comprehensive research gap report as Markdown (.md) or PDF (.pdf) (user-scoped)."""
    if export_format.lower() == "pdf":
        return export_paper_report_pdf(paper_id, user=user)

    user_id = user["email"] if user else "guest"
    try:
        result = research_service.export_paper_report(paper_id, format=export_format, user_id=user_id)
        if isinstance(result, dict) and result.get("status") == "error":
            raise HTTPException(status_code=404, detail=result.get("error", "Export failed"))

        safe_filename = re.sub(r'[^a-zA-Z0-9_-]', '_', paper_id)
        return Response(
            content=str(result),
            media_type="text/markdown; charset=utf-8",
            headers={
                "Content-Disposition": f'attachment; filename="research_report_{safe_filename}.md"',
                "Access-Control-Expose-Headers": "Content-Disposition",
            },
        )
    except HTTPException:
        raise
    except FileNotFoundError as fnf:
        raise HTTPException(status_code=404, detail=str(fnf))
    except PermissionError:
        raise
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Export error: {type(e).__name__}")


@app.post("/api/analyze")
def analyze_research_gaps(
    req: AnalyzeRequest,
    request: Request,
    api_key: Optional[str] = Depends(get_user_llm_key),
    user: Optional[Dict[str, Any]] = Depends(get_current_user_optional),
):
    """Execute autonomous LangGraph multi-stage reasoning workflow across all user-scoped indexed papers."""
    user_id = user["email"] if user else "guest"
    _enforce_rate_limit(request, bucket="analyze", user_id=user_id)
    if not req.query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty.")
    res = research_service.analyze_gaps(req.query, user_id=user_id, api_key=api_key)
    if res.get("blocked"):
        raise HTTPException(status_code=400, detail=res.get("answer", "Query blocked by security guardrails."))
    return res


@app.get("/api/stats")
def get_system_stats(user: Optional[Dict[str, Any]] = Depends(get_current_user_optional)):
    """Retrieve user-scoped corpus statistics, total chunks, and system health."""
    user_id = user["email"] if user else "guest"
    return research_service.get_stats(user_id=user_id)

# -----------------------------------------------------------------------------
# Static Files & Frontend SPA Mounting
# -----------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent.parent.parent
FRONTEND_DIST = BASE_DIR / "frontend" / "dist"
FRONTEND_DIR = BASE_DIR / "frontend"

target_static_dir = str(FRONTEND_DIST) if FRONTEND_DIST.exists() and (FRONTEND_DIST / "index.html").exists() else str(FRONTEND_DIR)

if os.path.exists(target_static_dir) and os.path.exists(os.path.join(target_static_dir, "index.html")):
    app.mount("/", StaticFiles(directory=target_static_dir, html=True), name="frontend")
else:
    @app.get("/")
    def read_root():
        return {
            "message": "AI Research Gap Finder API is running.",
            "docs_url": "/docs",
            "health_url": "/api/health"
        }

if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)
