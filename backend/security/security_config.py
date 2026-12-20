"""Centralized, Pydantic-validated security configuration for ScrutinAI."""

import os
from typing import List
from pydantic import BaseModel, Field, field_validator


def _env_bool(key: str, default: bool) -> bool:
    val = os.getenv(key)
    if val is None:
        return default
    return str(val).strip().lower() in ("1", "true", "yes", "on")


def _env_int(key: str, default: int) -> int:
    val = os.getenv(key)
    if val is None or not str(val).strip():
        return default
    try:
        return int(val)
    except ValueError:
        return default


def _env_float(key: str, default: float) -> float:
    val = os.getenv(key)
    if val is None or not str(val).strip():
        return default
    try:
        return float(val)
    except ValueError:
        return default


class SecurityConfigModel(BaseModel):
    """Validated security limits, thresholds, and feature toggles."""

    # Upload & PDF Validation Limits
    MAX_FILE_SIZE_MB: int = Field(default=50, ge=1, le=200)
    MAX_PDF_PAGES: int = Field(default=150, ge=1, le=1000)
    MAX_BATCH_UPLOAD_FILES: int = Field(default=10, ge=1, le=50)
    SCAN_PDF_ACTIVE_CONTENT: bool = Field(default=True)
    CLAMAV_ENABLED: bool = Field(default=False)

    # Input & Query Limits
    MAX_INPUT_CHARS: int = Field(default=4000, ge=100, le=32000)
    MAX_CHUNKS_PER_QUERY: int = Field(default=10, ge=1, le=50)
    MAX_CONTEXT_TOKENS: int = Field(default=6000, ge=500, le=32000)
    MAX_OUTPUT_TOKENS: int = Field(default=4096, ge=128, le=16384)

    # Multi-Agent & LLM Execution Limits
    MAX_AGENT_STEPS: int = Field(default=12, ge=1, le=50)
    AGENT_TIMEOUT_SECONDS: float = Field(default=60.0, ge=5.0, le=300.0)
    AGENT_PER_STEP_TIMEOUT_SECONDS: float = Field(default=25.0, ge=2.0, le=120.0)
    LLM_TIMEOUT_SECONDS: float = Field(default=50.0, ge=5.0, le=300.0)
    MAX_PAPERS_PER_AGENT_RUN: int = Field(default=5, ge=1, le=20)

    # Rate Limiting & Budgets
    MAX_REQUESTS_PER_MINUTE: int = Field(default=60, ge=5, le=1000)
    MAX_UPLOADS_PER_MINUTE: int = Field(default=20, ge=1, le=200)
    MAX_AUTH_ATTEMPTS_PER_MINUTE: int = Field(default=15, ge=3, le=100)
    MAX_DAILY_LLM_BUDGET: int = Field(default=250, ge=10, le=100000)

    # Guardrail Feature Flags
    PII_DETECTION_ENABLED: bool = Field(default=True)
    PII_MASKING_ENABLED: bool = Field(default=True)
    PROMPT_INJECTION_CHECK_ENABLED: bool = Field(default=True)
    PROMPT_INJECTION_BLOCK_THRESHOLD: float = Field(default=0.75, ge=0.1, le=1.0)
    INDIRECT_INJECTION_REDACT_ENABLED: bool = Field(default=True)
    OUTPUT_VALIDATION_ENABLED: bool = Field(default=True)
    REQUIRE_CITATIONS: bool = Field(default=True)
    SECURITY_LOGGING_ENABLED: bool = Field(default=True)

    # Authentication & CORS Hardening
    ALLOW_UNVERIFIED_GOOGLE_AUTH: bool = Field(default=False)
    GOOGLE_CLIENT_ID: str = Field(default="")
    ALLOWED_ORIGINS: List[str] = Field(
        default_factory=lambda: [
            "http://localhost:8000",
            "http://127.0.0.1:8000",
            "https://ai-research-gap-finder-wine.vercel.app",
        ]
    )
    ALLOWED_EXTERNAL_DOMAINS: List[str] = Field(
        default_factory=lambda: [
            "arxiv.org",
            "biorxiv.org",
            "medrxiv.org",
            "pubmed.ncbi.nlm.nih.gov",
            "ncbi.nlm.nih.gov",
            "nature.com",
            "ieee.org",
            "ieeexplore.ieee.org",
            "acm.org",
            "dl.acm.org",
            "sciencedirect.com",
            "semanticscholar.org",
            "openalex.org",
            "doi.org",
            "crossref.org",
            "springer.com",
            "link.springer.com",
            "frontiersin.org",
            "mdpi.com",
            "jstor.org",
            "pnas.org",
            "openreview.net",
            "cell.com",
            "thelancet.com",
            "nber.org",
            "scholar.google.com",
            "aclanthology.org",
            "aclweb.org",
            "proceedings.mlr.press",
            "neurips.cc",
            "papers.nips.cc",
            "wiley.com",
            "onlinelibrary.wiley.com",
            "tandfonline.com",
            "sagepub.com",
            "journals.sagepub.com",
            "academic.oup.com",
            "cambridge.org",
            "plos.org",
            "journals.plos.org",
            "researchgate.net",
            "ssrn.com",
            "papers.ssrn.com",
            "europepmc.org",
            "pmc.ncbi.nlm.nih.gov",
            "huggingface.co",
            "eric.ed.gov",
            "worldbank.org",
            "imf.org",
            "fao.org",
            "icar.org.in",
            "gov.in",
            "nic.in",
        ]
    )

    @field_validator("ALLOWED_ORIGINS", mode="before")
    @classmethod
    def _parse_origins(cls, v):
        if isinstance(v, str):
            return [item.strip() for item in v.split(",") if item.strip()]
        return v

    @classmethod
    def from_env(cls) -> "SecurityConfigModel":
        """Build validated security configuration from environment variables."""
        env_origins = os.getenv("ALLOWED_ORIGINS", "")
        origins = (
            [o.strip() for o in env_origins.split(",") if o.strip()]
            if env_origins.strip()
            else [
                "http://localhost:8000",
                "http://127.0.0.1:8000",
                "https://ai-research-gap-finder-wine.vercel.app",
            ]
        )
        is_serverless = bool(os.environ.get("VERCEL") or os.environ.get("AWS_LAMBDA_FUNCTION_NAME"))
        default_agent_timeout = 55.0 if is_serverless else 150.0
        default_step_timeout = 25.0 if is_serverless else 55.0
        default_llm_timeout = 50.0 if is_serverless else 120.0
        return cls(
            MAX_FILE_SIZE_MB=_env_int("MAX_FILE_SIZE_MB", _env_int("MAX_UPLOAD_SIZE_MB", 50)),
            MAX_PDF_PAGES=_env_int("MAX_PDF_PAGES", 150),
            MAX_BATCH_UPLOAD_FILES=_env_int("MAX_BATCH_UPLOAD_FILES", 10),
            SCAN_PDF_ACTIVE_CONTENT=_env_bool("SCAN_PDF_ACTIVE_CONTENT", True),
            CLAMAV_ENABLED=_env_bool("CLAMAV_ENABLED", False),
            MAX_INPUT_CHARS=_env_int("MAX_INPUT_CHARS", 4000),
            MAX_CHUNKS_PER_QUERY=_env_int("MAX_CHUNKS_PER_QUERY", 10),
            MAX_CONTEXT_TOKENS=_env_int("MAX_CONTEXT_TOKENS", 6000),
            MAX_OUTPUT_TOKENS=_env_int("MAX_OUTPUT_TOKENS", 4096),
            MAX_AGENT_STEPS=_env_int("MAX_AGENT_STEPS", 12),
            AGENT_TIMEOUT_SECONDS=_env_float("AGENT_TIMEOUT_SECONDS", default_agent_timeout),
            AGENT_PER_STEP_TIMEOUT_SECONDS=_env_float("AGENT_PER_STEP_TIMEOUT_SECONDS", default_step_timeout),
            LLM_TIMEOUT_SECONDS=_env_float("LLM_TIMEOUT_SECONDS", default_llm_timeout),
            MAX_PAPERS_PER_AGENT_RUN=_env_int("MAX_PAPERS_PER_AGENT_RUN", 5),
            MAX_REQUESTS_PER_MINUTE=_env_int("MAX_REQUESTS_PER_MINUTE", 60),
            MAX_UPLOADS_PER_MINUTE=_env_int("MAX_UPLOADS_PER_MINUTE", 20),
            MAX_AUTH_ATTEMPTS_PER_MINUTE=_env_int("MAX_AUTH_ATTEMPTS_PER_MINUTE", 15),
            MAX_DAILY_LLM_BUDGET=_env_int("MAX_DAILY_LLM_BUDGET", 250),
            PII_DETECTION_ENABLED=_env_bool("PII_DETECTION_ENABLED", True),
            PII_MASKING_ENABLED=_env_bool("PII_MASKING_ENABLED", True),
            PROMPT_INJECTION_CHECK_ENABLED=_env_bool("PROMPT_INJECTION_CHECK_ENABLED", True),
            PROMPT_INJECTION_BLOCK_THRESHOLD=_env_float("PROMPT_INJECTION_BLOCK_THRESHOLD", 0.75),
            INDIRECT_INJECTION_REDACT_ENABLED=_env_bool("INDIRECT_INJECTION_REDACT_ENABLED", True),
            OUTPUT_VALIDATION_ENABLED=_env_bool("OUTPUT_VALIDATION_ENABLED", True),
            REQUIRE_CITATIONS=_env_bool("REQUIRE_CITATIONS", True),
            SECURITY_LOGGING_ENABLED=_env_bool("SECURITY_LOGGING_ENABLED", True),
            ALLOW_UNVERIFIED_GOOGLE_AUTH=_env_bool("ALLOW_UNVERIFIED_GOOGLE_AUTH", False),
            GOOGLE_CLIENT_ID=os.getenv("GOOGLE_CLIENT_ID", "").strip(),
            ALLOWED_ORIGINS=origins,
        )


security_config = SecurityConfigModel.from_env()


def reload_security_config() -> SecurityConfigModel:
    """Reload configuration from environment (useful in tests)."""
    updated = SecurityConfigModel.from_env()
    for field_name in SecurityConfigModel.model_fields:
        setattr(security_config, field_name, getattr(updated, field_name))
    return security_config
