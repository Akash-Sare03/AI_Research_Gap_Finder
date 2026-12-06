# AI Security Layer Implementation Guide — ScrutinAI (AI Research Gap Finder)

> **Engineering Alignment Note:** This document describes the technical security architecture and implemented controls inside ScrutinAI, engineered with reference to the **OWASP Top 10 for LLM Applications (2025)**, **OWASP RAG Security Cheat Sheet**, **NIST AI Risk Management Framework (AI RMF 1.0 + NIST AI 600-1 Generative AI Profile)**, and **MITRE ATLAS**. This alignment is an engineering reference and does **not** claim formal audit certification.

---

## 1. Architecture Overview

All existing functionality (PDF upload + SHA-256 deduplication, PyPDF text extraction & chunking, hybrid 70% vector / 30% BM25 retrieval, 3-layer grounded Q&A, 9-section analysis, 5-agent LangGraph/autonomous discovery, online literature comparison, Markdown/PDF export, auth/guest quota, and caching) is preserved cleanly behind a modular defense-in-depth layer under `backend/security/`.

### Security Module Layout (`backend/security/`)

| Module | Primary Symbols | Responsibility |
| :--- | :--- | :--- |
| `security_config.py` | `SecurityConfigModel`, `security_config`, `reload_security_config` | Centralized, Pydantic-validated security toggles, upload limits, context caps, agent bounds, rate limits, and domain allowlists |
| `input_guard.py` | `InputGuard`, `InputGuardResult`, `input_guard` | Layer 1 input validation: control-char stripping, `MAX_INPUT_CHARS` enforcement, identifier sanitization, injection & PII screening |
| `prompt_injection.py` | `PromptInjectionDetector`, `InjectionDetectionResult`, `prompt_injection_detector` | Direct & indirect prompt injection rules, Unicode/zero-width normalization, Base64 payload decoding, academic-framing false-positive dampener, `<untrusted_document_data>` delimiter framing |
| `document_scanner.py` | `DocumentScanner`, `DocumentScanResult`, `document_scanner` | Path-traversal rejection, `.pdf` extension + `%PDF-` signature validation, size limits, `/JavaScript` & `/Launch` blocking, `MAX_PDF_PAGES`, safe UUID upload paths, optional `clamscan` hook |
| `retrieval_guard.py` | `RetrievalGuard`, `RetrievalValidationResult`, `retrieval_guard` | Layer 2 retrieval authorization: strict `user_id` ownership verification, indirect injection neutralization inside chunks, PII masking, context token/chunk caps, outbound academic domain allowlist (`validate_external_url`) |
| `agent_permissions.py` | `AgentSecurityController`, `AgentPermissionError`, `AGENT_POLICY_MATRIX`, `FORBIDDEN_TOOLS`, `agent_security` | Layer 3–4 execution governance: per-node/per-agent least-privilege allowlists, deny-list of dangerous system tools, wall-clock timeouts (`run_with_timeout`), LangGraph state bounds (`MAX_AGENT_STEPS`), inter-agent sanitization |
| `citation_validator.py` | `CitationValidator`, `CitationValidationReport`, `citation_validator` | Page-range validation against paper length, lexical grounding overlap ratio, unverified-page annotation (`sanitize_out_of_range_pages`), transparent `evidence_tier` labeling |
| `output_validator.py` | `OutputGuard`, `OutputValidationResult`, `QAResponseSchema`, `output_guard` | Layer 5 output guardrails: system prompt & secret leak blocking, unsafe HTML/JS stripping, Pydantic schema validation (`is_calibrated_probability=False`), domain-consistency check (e.g. preventing agricultural PMFBY papers from drifting into AI/RAG terminology) |
| `pii_detector.py` | `PIIDetector`, `PIIScanResult`, `pii_detector` | Regex + Luhn credit-card validation for Groq/OpenAI/Tavily/AWS keys, JWTs, private keys, SSNs, phones, emails (with optional Microsoft Presidio hook) |
| `rate_limiter.py` | `SlidingWindowRateLimiter`, `rate_limiter` | Thread-safe sliding-window per-minute API throttling (`MAX_REQUESTS_PER_MINUTE`, `MAX_AUTH_ATTEMPTS_PER_MINUTE`, upload throttling) and `MAX_DAILY_LLM_BUDGET` enforcement |
| `audit_logger.py` | `SecurityAuditLogger`, `audit_logger` | Structured JSONL security event logger (`security_audit.jsonl`) with automatic redaction of keys, tokens, passwords, prompts, and raw document chunks |

---

## 2. Five-Layer Guardrail Enforcement Flow

1. **Layer 1 — Input & Upload Perimeter (`backend/api/main.py`, `InputGuard`, `DocumentScanner`)**:
   - FastAPI middleware enforces sliding-window rate limits (`MAX_REQUESTS_PER_MINUTE`) and sets `X-Content-Type-Options: nosniff`, `X-Frame-Options: SAMEORIGIN`, and `Referrer-Policy: strict-origin-when-cross-origin`.
   - `/api/upload` and `/api/upload/batch` scan raw uploaded bytes via `document_scanner.scan_pdf_bytes(...)` before disk writes, enforce `MAX_FILE_SIZE_MB` / `MAX_PDF_PAGES` / `MAX_BATCH_UPLOAD_FILES`, reject path traversal and active `/JavaScript` / `/Launch` payloads, and resolve UUID filenames via `resolve_safe_upload_path(...)`.
   - Q&A and `/api/analyze` screen queries through `input_guard.validate_query(...)`, blocking direct instruction overrides, jailbreaks, Base64 payloads, and system prompt extraction while dampening false positives on benign academic security questions.

2. **Layer 2 — Workspace-Isolated RAG & Retrieval (`chroma_store.py`, `hybrid.py`, `retriever.py`, `RetrievalGuard`, `ResearchService`)**:
   - Vector search (`search`, `search_with_filter`), BM25 keyword search, `get_paper_chunks`, and `delete_paper` enforce strict `user_id` ownership (`RetrievalGuard.is_owner_authorized`). Authenticated users access only their own documents; `"guest"` accesses only `"guest"`/`"global"` legacy public workspace items.
   - Attempting to read, query, analyze, export, or delete another user's `paper_id` raises `PermissionError`, returning **HTTP 403 Forbidden** and logging `cross_user_access_attempt`.
   - Memory (`_mem_cache_key`) and disk caches (`_get_cache_path`) are strictly isolated per `user_id`.
   - Fixed inverted cosine-distance scoring in `HybridRetriever._combine_results` (`1.0 - distance` similarity ordering).
   - Retrieved chunks are sanitized for indirect injections (`sanitize_untrusted_content`), capped (`MAX_CHUNKS_PER_QUERY`, `MAX_CONTEXT_TOKENS`), and enclosed inside `<untrusted_document_data>` / `<UNTRUSTED_PAPER_EXCERPTS>` XML boundaries. External academic links are filtered against `ALLOWED_EXTERNAL_DOMAINS`.

3. **Layers 3 & 4 — Multi-Agent Governance (`research_agent.py`, `autonomous_discovery_engine.py`, `AgentSecurityController`)**:
   - Both the LangGraph `ResearchAgent` nodes (`understand_query`, `retrieve_evidence`, `analyze_papers`, `detect_gaps`, `critic`, `generate_response`) and the 5 discovery agents (`ConceptMapper`, `IdeaTheorist`, `PeerReferee`, `SelfCorrectionLead`, `BlueprintArchitect`) authorize every operation/tool against `AGENT_POLICY_MATRIX`.
   - `FORBIDDEN_TOOLS` (`shell_exec`, `subprocess`, `filesystem_write`, `filesystem_delete`, `arbitrary_http_fetch`, `env_read`, `database_raw_sql`, `modify_security_config`) fail closed via `AgentPermissionError`.
   - Bounded by LangGraph `recursion_limit`, `MAX_AGENT_STEPS`, and per-step wall-clock timeouts (`run_with_timeout`). Inter-agent outputs are sanitized and stripped of reserved override keys (`__security_override__`, `api_key`) via `sanitize_inter_agent_payload`.

4. **Layer 5 — Output, Citation & Client XSS Defense (`OutputGuard`, `CitationValidator`, `frontend/app.js`)**:
   - `OutputGuard.validate_llm_response` blocks prompt leakage and leaked secrets, strips dangerous HTML/event handlers/JS URIs, verifies page citations against document bounds via `CitationValidator`, checks agricultural/non-AI domain consistency, and tags `evidence_tier` + `is_calibrated_probability=False`.
   - `frontend/app.js` applies client-side DOMParser sanitization (`sanitizeHtml`, `renderSafeMarkdown`) on Markdown rendering sinks (`marked.parse(...)`) and scheme-checks external links (`sanitizeUrl`).

---

## 3. Framework Alignment Mapping

### OWASP Top 10 for LLM Applications (2025) & OWASP RAG Security Cheat Sheet

| Threat Category | Engineering Control in ScrutinAI | Primary Modules |
| :--- | :--- | :--- |
| **LLM01 Prompt Injection (Direct & Indirect)** | Multi-signal direct detector + academic framing dampener; indirect chunk sanitization + XML boundary framing + system boundary instruction | `prompt_injection.py`, `input_guard.py`, `retrieval_guard.py`, `llm.py`, `research_service.py` |
| **LLM02 Sensitive Information Disclosure** | `SECRET_KEY` loaded from env / generated outside git; `users.json` API key encryption at rest (`enc:v1:...`); PII/secret masking before LLM calls & in audit logs; sanitized HTTP 500 errors; `/api/security/status` exposes zero secrets | `config.py`, `auth.py`, `pii_detector.py`, `audit_logger.py`, `main.py` |
| **LLM03 Supply Chain Vulnerabilities** | Exact `requirements.txt` separation preserving lightweight Vercel bundle; CI `bandit` + `pip-audit` checks | `requirements.txt`, `.github/workflows/ci-cd.yml` |
| **LLM04 Data and Model Poisoning (RAG)** | Strict `user_id` ownership metadata checks; user-scoped memory/disk caches; indirect injection redaction; PDF active-content rejection | `chroma_store.py`, `retrieval_guard.py`, `document_scanner.py`, `research_service.py` |
| **LLM05 Improper Output Handling** | Server-side HTML/JS stripping, Pydantic `QAResponseSchema`, and client-side DOMParser sanitization (`renderSafeMarkdown`, `sanitizeUrl`) | `output_validator.py`, `frontend/app.js` |
| **LLM06 Excessive Agency** | Least-privilege `AGENT_POLICY_MATRIX`, `FORBIDDEN_TOOLS` deny-list, `AgentPermissionError`, inter-agent sanitization, SSRF domain allowlist | `agent_permissions.py`, `research_agent.py`, `autonomous_discovery_engine.py`, `external_researcher.py` |
| **LLM07 System Prompt Leakage** | Direct extraction filters + output leak detector blocking disclosure of boundary prompts or credentials | `prompt_injection.py`, `output_validator.py` |
| **LLM08 Vector and Embedding Weaknesses** | Mandatory owner filtering across semantic, filter, chunk, and delete queries; fixed cosine-distance scoring; separate user paper IDs on hash/stem collision | `chroma_store.py`, `hybrid.py`, `research_service.py` |
| **LLM09 Misinformation** | Grounded `[Page X]` range checks, unverified-page annotation, transparent `evidence_tier`, `is_calibrated_probability: False`, PMFBY word-boundary domain detection & consistency check | `citation_validator.py`, `output_validator.py`, `novel_discovery.py` |
| **LLM10 Unbounded Consumption** | Size/page/batch PDF limits, query & context caps, `MAX_OUTPUT_TOKENS`, sliding-window rate limits, `MAX_DAILY_LLM_BUDGET`, `MAX_AGENT_STEPS`, step timeouts | `security_config.py`, `rate_limiter.py`, `document_scanner.py`, `agent_permissions.py`, `llm.py` |

### NIST AI RMF 1.0 (+ NIST AI 600-1 GenAI Profile)

- **GOVERN**: Centralized policy definitions (`SecurityConfigModel`, `AGENT_POLICY_MATRIX`), `.env.example` documentation, structured non-PII `security_audit.jsonl` logging.
- **MAP**: Threat audit documented in `SECURITY_AUDIT.md`, domain classification fixes (`Agricultural Economics & Crop Insurance`), clear separation of evidence vs speculative tiers.
- **MEASURE**: 53 automated tests in `security_tests/`, Promptfoo red-team config (`security_tests/promptfooconfig.yaml`), `bandit`, and latency micro-benchmarks.
- **MANAGE**: Defense-in-depth fail-closed checks (`InputGuard`, `DocumentScanner`, `RetrievalGuard`, `AgentSecurityController`, `OutputGuard`, `SlidingWindowRateLimiter`) with CI regression gates in `.github/workflows/ci-cd.yml`.

### MITRE ATLAS Techniques Mitigated

- **AML.T0051 / AML.T0051.001 (LLM Prompt Injection: Direct & Indirect)**: `PromptInjectionDetector`, XML boundary framing, and `RetrievalGuard` chunk neutralization.
- **AML.T0054 / AML.T0057 (LLM Data Leakage & Prompt Extraction)**: `PIIDetector`, `OutputGuard` leakage blocker, encrypted key storage, user workspace isolation.
- **AML.T0048 / AML.T0040 (External Abuse / Resource Exhaustion via ML)**: `SlidingWindowRateLimiter`, `MAX_DAILY_LLM_BUDGET`, `MAX_PDF_PAGES`, agent timeouts & step limits.

---

## 4. Configuration Reference (`.env.example`)

Key security environment variables documented in `.env.example`:
- **Auth & CORS**: `SECRET_KEY`, `SESSION_EXPIRE_DAYS`, `GOOGLE_CLIENT_ID`, `ALLOW_UNVERIFIED_GOOGLE_AUTH` (`false` in production), `ALLOWED_ORIGINS`
- **Upload Limits**: `MAX_FILE_SIZE_MB` (`50`), `MAX_PDF_PAGES` (`150`), `MAX_BATCH_UPLOAD_FILES` (`10`), `SCAN_PDF_ACTIVE_CONTENT` (`true`), `CLAMAV_ENABLED` (`false`)
- **RAG & Agent Limits**: `MAX_INPUT_CHARS` (`4000`), `MAX_CHUNKS_PER_QUERY` (`10`), `MAX_CONTEXT_TOKENS` (`6000`), `MAX_OUTPUT_TOKENS` (`4096`), `MAX_AGENT_STEPS` (`12`), `AGENT_TIMEOUT_SECONDS` (`60`), `AGENT_PER_STEP_TIMEOUT_SECONDS` (`25`), `MAX_PAPERS_PER_AGENT_RUN` (`5`)
- **Quotas & Guardrail Flags**: `MAX_REQUESTS_PER_MINUTE` (`60`), `MAX_UPLOADS_PER_MINUTE` (`20`), `MAX_AUTH_ATTEMPTS_PER_MINUTE` (`15`), `MAX_DAILY_LLM_BUDGET` (`250`), `PII_DETECTION_ENABLED`, `PII_MASKING_ENABLED`, `PROMPT_INJECTION_CHECK_ENABLED`, `PROMPT_INJECTION_BLOCK_THRESHOLD` (`0.75`), `INDIRECT_INJECTION_REDACT_ENABLED`, `OUTPUT_VALIDATION_ENABLED`, `REQUIRE_CITATIONS`, `SECURITY_LOGGING_ENABLED`
