# ScrutinAI Security Audit & Baseline Assessment

**Project:** ScrutinAI — AI Research Gap Finder  
**Audit Branch:** `feature/ai-security-layer` (Baseline Rollback Point: `ced15b597d06abc1bb888e21b18ca7f6e2b84477`)  
**Audit Methodology:** Direct line-by-line inspection of backend, agent, retrieval, vector store, frontend, and CI/CD source files; baseline automated test execution; dependency & deployment constraint evaluation.  
**Important Note:** Claims in documentation (e.g., `DOCUMENTATION.md`, `README.md`, `Instructions.txt`) were cross-checked strictly against actual source code; discrepancies are noted below.

---

## 1. Executive Summary & Architectural Reality Check

ScrutinAI is a FastAPI + Vanilla JS research assistant backed by Groq LLMs, LangChain/LangGraph, ChromaDB (with a pure-Python SQLite `LightweightVectorStore` fallback for Vercel), BM25Okapi, PyPDF, and ReportLab.

### Documentation vs. Actual Source Code Discrepancies Found
1. **5-Agent Autonomous Discovery Engine (`backend/analysis/autonomous_discovery_engine.py`)**: Documentation describes it as a compiled LangGraph `StateGraph`. In the actual code, `AutonomousDiscoveryEngine.run_discovery_pipeline()` invokes five sequential Python methods (`_agent_ontology_mapper`, `_agent_hypothesis_actor`, `_agent_adversarial_critic`, `_agent_self_correction`, `_agent_synthesizer`) without LangGraph orchestration, state validation, or execution bounds. Meanwhile, `backend/agents/research_agent.py` *does* implement a LangGraph `StateGraph` (`ResearchAgent`), but `/api/analyze` fails with `AttributeError` because `ResearchService.analyze_gaps` is unimplemented.
2. **Privacy / Local Processing Claims (`frontend/index.html:892`)**: While embeddings can be generated locally via `sentence-transformers/all-MiniLM-L6-v2` (or `DeterministicEmbedder` in serverless), all retrieved paper excerpts, titles, metadata, and user questions are transmitted externally to **Groq Cloud API** (and external search queries to **Tavily / DuckDuckGo**). The pipeline is **hybrid**, not fully local.
3. **Workspace Isolation (`backend/services/research_service.py`, `backend/vectorstore/chroma_store.py`)**: Paper listing (`GET /api/papers`) and duplicate hashing (`find_paper_by_hash`) check `user_id`, **but** RAG Q&A, paper analysis, summaries, novel discovery, online comparison, exports, and in-memory/disk caches are **not** isolated by `user_id`.
4. **PMFBY Domain Misclassification Root Cause (`backend/analysis/novel_discovery.py:21-31`)**: `NovelDiscovery.detect_domain()` uses substring matching (`'rag' in combined_text`, `'llm' in combined_text`, `'agent' in combined_text`, `'prompt' in combined_text`), causing words like *"coveRAGe"*, *"aveRAGe"*, *"insurance agent"*, and *"prompt settlement"* in agricultural insurance papers (e.g., PMFBY) to falsely match `"AI / Machine Learning"`, triggering hardcoded AI/ML fallback templates.

---

## 2. Existing Security Controls (Verified in Source)

| Area | Implemented Control | Location | Verification Status |
|---|---|---|---|
| **Password Hashing** | Salted PBKDF2-SHA256 (100,000 iterations, 16-byte random hex salt) + `hmac.compare_digest` | `backend/core/auth.py:17-42` | Verified |
| **Session Tokens** | Custom HMAC-SHA256 JWT-like token signing & expiry verification | `backend/core/auth.py:208-255` | Verified (uses hardcoded default key if env unset) |
| **API Key Masking** | `mask_api_key()` returns only `xxxx...yyyy` to frontend | `backend/core/auth.py:182-194, 284-290` | Verified |
| **Guest Quota** | In-memory `GuestQuotaTracker` (12 ops/day/IP) on `get_user_llm_key` endpoints | `backend/core/auth.py:315-380` | Verified (ephemeral in-memory only) |
| **Single Upload Checks** | `.pdf` suffix, `MAX_UPLOAD_SIZE_MB` (50MB), `%PDF-` header magic bytes check | `backend/api/main.py:270-287` | Verified (missing on `/api/upload/batch` size check) |
| **ChromaDB Listing Filter** | `get_all_papers_metadata(user_id)` and `find_paper_by_hash(file_hash, user_id)` filter by `user_id` | `backend/vectorstore/chroma_store.py:141-221, 404-487` | Verified |
| **Frontend Partial XSS Escaping** | `escapeHtml()` used in toast notifications, paper cards, snippet previews, and agent modals | `frontend/app.js:254, 985-988, 1250, 1832-1840` | Verified (missing on `marked.parse()` & links) |
| **ReportLab XML Escaping** | `clean_xml_text()` runs `html.escape()` before building PDF paragraphs | `backend/services/report_generator.py:90-98` | Verified |
| **CI Syntax & Smoke Checks** | GitHub Actions runs `flake8` (`E9,F63,F7,F82`) and `tests/test_smoke.py` | `.github/workflows/ci-cd.yml:31-55` | Verified |

---

## 3. Identified Vulnerabilities & Missing Security Controls

### Critical & High-Severity Vulnerabilities

| ID | Vulnerability | Affected Component(s) | OWASP LLM 2025 / AppSec |
|---|---|---|---|
| **VULN-01** | **Unverified Google OAuth Identity Takeover**: `/api/auth/google` accepts raw `email` without verifying Google OAuth JWT `credential` signature, issuing valid 7-day tokens for any email. | `backend/api/main.py:162-175`, `backend/core/auth.py:131-157` | Broken Authentication |
| **VULN-02** | **Password Overwrite Account Takeover & Auto-Registration on Login**: `authenticate_user` creates accounts automatically if missing and overwrites empty `password_hash` (e.g., Google/guest users) with whatever password an attacker submits on `/api/auth/login`. | `backend/core/auth.py:105-130` | Broken Authentication |
| **VULN-03** | **Hardcoded Fallback `SECRET_KEY`**: `Config.SECRET_KEY` defaults to `"academic-research-gap-finder-secret-key-2026-super-secure-token"` committed to Git, allowing offline session token forgery if `SECRET_KEY` env var is unset. | `backend/core/config.py:49` | Cryptographic Failures |
| **VULN-04** | **Cross-User Document Leakage & IDOR**: `answer_question`, `get_paper_analysis`, `get_novel_discovery`, `get_autonomous_agent_discovery`, `get_simplified_summary`, `get_online_comparison`, `get_paper_metrics`, `get_paper_citations`, `export_paper_report`, `HybridRetriever`, `Retriever`, and `LightweightVectorStore.search_with_filter` query strictly by `paper_id` (predictable from filename) without checking `user_id` ownership. | `backend/api/main.py:367-484`, `backend/services/research_service.py`, `backend/vectorstore/chroma_store.py`, `backend/retrieval/hybrid.py` | LLM02, LLM08 |
| **VULN-05** | **Cross-User Cache Poisoning & Leakage**: Memory caches and disk caches (`backend/cache/{type}_{paper_id}.json`) key solely on `paper_id`, serving User A's private paper analysis and Q&A history to User B. | `backend/services/research_service.py:144-191, 288-300, 592-893` | LLM02, LLM08 |
| **VULN-06** | **Arbitrary Path Traversal on PDF Upload**: `temp_path = upload_dir / file.filename` writes unsanitized `file.filename` directly to filesystem in `/api/upload` and `/api/upload/batch`. Batch upload also omits file size checks. | `backend/api/main.py:275, 300-343` | Path Traversal / DoS |
| **VULN-07** | **Cross-User Deletion & Incomplete Deletion**: `ChromaStore.delete_paper` falls back to `where={"paper_id": paper_id}` across all users on exception; `LightweightVectorStore.delete_paper` deletes globally for guest mode; uploaded PDF files on disk are never deleted. | `backend/vectorstore/chroma_store.py:128-134, 368-386`, `backend/services/research_service.py:1209-1213` | Broken Access Control |
| **VULN-08** | **Zero Prompt Injection Protection (Direct & Indirect)**: User chat queries, extracted PDF text chunks, PDF title metadata, and external web search snippets are interpolated directly into LLM f-string prompts with no screening, boundary tags, or instruction/data separation. | `backend/services/research_service.py`, `paper_analyzer.py`, `research_agent.py`, `autonomous_discovery_engine.py`, `online_comparator.py` | LLM01 |
| **VULN-09** | **Frontend XSS via Unsanitized `marked.parse()` & External URLs**: `frontend/app.js` renders raw LLM output, user chat messages, and Markdown reports via `marked.parse(...)` directly into `innerHTML` without HTML sanitization; external URLs (`p.url`) are inserted directly into `href` without scheme validation (`javascript:` risk). | `frontend/app.js:1205, 1258, 1687, 1698, 1725` | LLM05 (Improper Output Handling) |
| **VULN-10** | **CORS Wildcard + Credentials**: `CORSMiddleware` configures `allow_origins=["*"]` with `allow_credentials=True`. | `backend/api/main.py:38-44` | Security Misconfiguration |
| **VULN-11** | **Unbounded Consumption & Missing Rate Limiting**: No per-minute rate limit middleware; no `MAX_PDF_PAGES`, `MAX_INPUT_CHARS`, `MAX_CONTEXT_TOKENS`, `MAX_OUTPUT_TOKENS`, `MAX_AGENT_STEPS`, or `AGENT_TIMEOUT_SECONDS`; `/api/auth/verify-key` is unauthenticated and hits Groq API. | `backend/api/main.py`, `backend/core/llm.py`, `backend/agents/research_agent.py` | LLM10 |
| **VULN-12** | **Plaintext API Key Storage & Missing Encryption at Rest**: User `gsk_...` Groq API keys are stored in plaintext in `data/users.json` without file locking. | `backend/core/auth.py:57-71, 159-180` | LLM02 / Cryptographic Storage |
| **VULN-13** | **Output Hallucination, Unvalidated Citations & Domain Misclassification (PMFBY)**: No citation/page verification against source chunks/PDF page range, uncalibrated hash-based/heuristic confidence scores, substring-based AI/ML misclassification (`'rag' in text`), and no distinction between evidence-backed, inferred, and speculative claims. | `backend/analysis/novel_discovery.py`, `backend/services/research_service.py`, `backend/analysis/autonomous_discovery_engine.py` | LLM09 (Misinformation) |
| **VULN-14** | **No Multi-Agent Permission Boundaries / Least Privilege**: `AutonomousDiscoveryEngine` and `ResearchAgent` do not validate shared state schemas, enforce per-agent allowed operations/tool allowlists, sanitize untrusted inter-agent outputs, or cap per-paper loops. | `backend/agents/research_agent.py`, `backend/analysis/autonomous_discovery_engine.py` | LLM06 (Excessive Agency) |
| **VULN-15** | **No PII Detection / Masking Before Cloud Inference**: Personal info in PDFs or queries is sent unredacted to Groq API; error handler exposes raw exception strings (`err_str`) in HTTP 500 responses. | `backend/core/llm.py`, `backend/api/main.py:80-87` | LLM02 |
| **VULN-16** | **Broken `/api/analyze` Endpoint**: Calls non-existent `research_service.analyze_gaps(req.query)`, causing HTTP 500 `AttributeError`. | `backend/api/main.py:485-490` | Reliability / Availability |
| **VULN-17** | **Missing Security Audit Logging & CI Security Gates**: No structured audit log for security events; `.github/workflows/ci-cd.yml` lacks SAST (`bandit`), dependency auditing (`pip-audit`), and adversarial security tests. | `.github/workflows/ci-cd.yml` | Logging & Monitoring / LLM03 |

---

## 4. OWASP Top 10 for LLM Applications (2025) Baseline Risk Mapping

| OWASP 2025 Risk | Baseline Status in ScrutinAI | Primary Gap Summary | Planned Mitigation Module |
|---|---|---|---|
| **LLM01: Prompt Injection** | Missing | Direct query + PDF chunk + web snippet injection | `prompt_injection.py`, `input_guard.py`, delimited prompts |
| **LLM02: Sensitive Info Disclosure** | Vulnerable | Cross-user retrieval/cache leaks, plaintext `users.json` keys, raw error details, unmasked PII to Groq | `pii_detector.py`, user-scoped authz, encrypted keys, sanitized errors |
| **LLM03: Supply Chain** | Partial | Pinned minimums in `requirements.txt`, no `pip-audit` or model/artifact checks | `pip-audit`, `bandit` in GitHub Actions, safe tool evaluation |
| **LLM04: Data & Model Poisoning** | Vulnerable | Unscanned PDFs, unvalidated RAG chunks/external snippets treated as truth | `document_scanner.py`, `retrieval_guard.py` |
| **LLM05: Improper Output Handling** | Vulnerable | Unsanitized `marked.parse()` XSS, unvalidated `href`, no schema checks | `output_validator.py`, frontend DOM sanitization |
| **LLM06: Excessive Agency** | Partial | `ResearchAgent` has `iteration < 3`; lacks tool allowlists, least privilege, step/timeout caps | `agent_permissions.py`, state/IO validation |
| **LLM07: System Prompt Leakage** | Vulnerable | No detection/filtering of system prompt extraction or leakage in outputs | `prompt_injection.py`, `output_validator.py` |
| **LLM08: Vector & Embedding Weaknesses** | Vulnerable | Vector/BM25/cache queries skip `user_id` check; filename-derived `paper_id` collisions | `retrieval_guard.py`, user-scoped `ChromaStore` & cache keys |
| **LLM09: Misinformation** | Vulnerable | No page-range or quote verification; PMFBY domain drift; synthetic confidence scores | `citation_validator.py`, `output_validator.py`, word-boundary domain fix |
| **LLM10: Unbounded Consumption** | Partial | Only guest 12/day limit; no rate limiter, page limit, token/budget/timeout caps | `rate_limiter.py`, `security_config.py`, timeouts |

---

## 5. Compatibility & Deployment Environment Analysis

### Deployment Constraints Observed
- **Vercel Serverless (`vercel.json`, `requirements.txt`, `api/index.py`)**: Uses ultra-lightweight pure-Python dependencies (zero PyTorch, zero C++ extensions, 250MB bundle ceiling, 60s max function timeout, `/tmp` writable storage). **Heavy ML/NLP libraries like `nemoguardrails`, `presidio-analyzer` + spaCy models (~500MB), `garak`, `pyrit`, or ClamAV binaries cannot fit inside Vercel's 250MB bundle.**
- **Render (`render.yaml`)**: Free tier 512MB RAM container with `requirements.txt`.
- **Local Python Environment**: Python 3.13.x (`pydantic 2.13.4`, `langchain 1.3.16`, `langgraph 1.2.11`, `chromadb 1.5.9`, `fastapi 0.141.1`). Note `sentence-transformers` + `torch` cold import via `langchain_text_splitters` currently takes ~115s on local disk; importing `langchain_text_splitters.character` directly (or keeping imports lean) avoids compounding startup latency.
- **Node.js**: `v22.20.0` / `npx 11.4.1` is available locally, making **Promptfoo** evaluation feasible in dev/CI without bloating Python `requirements.txt`.

### Compatibility Decisions for Optional Security Frameworks
1. **NVIDIA NeMo Guardrails (`0.25.0`)**: Heavy dependency footprint (`annoy`, Colang runtime, custom LangChain wrappers) and tight version coupling risks breaking `langchain 1.3.16` / `langgraph 1.2.11` / Vercel 250MB limit. **Decision:** Implement fast, deterministic, zero-bloat 5-layer Python + Pydantic guardrails in `backend/security/` as the primary production runtime, and document optional NeMo Guardrails evaluation/adapter config separately without breaking `requirements.txt`.
2. **Microsoft Presidio (`2.2.366`)**: Requires `spacy` + `en_core_web_lg`/`sm` models (~50-500MB) incompatible with Vercel 250MB limit. **Decision:** Implement high-precision regex + Luhn/context PII detector & masker in `backend/security/pii_detector.py` (works everywhere in <2ms, zero extra dependencies) with optional Presidio hook when `presidio_analyzer` is installed locally.
3. **ClamAV**: Daemon (`clamscan`) is not installed locally and unavailable on Vercel/Render free tier. **Decision:** Implement pure-Python PDF structural threat scanner (magic bytes, `%EOF`, `/JS`/`/JavaScript`, `/OpenAction`, `/AA`, `/Launch`, `/EmbeddedFiles`, excessive object/stream decompression bomb detection) plus optional `clamscan` hook if `CLAMAV_ENABLED=true` and binary is present.
4. **Promptfoo**: Compatible via Node `npx promptfoo` with zero impact on Python production bundle; add `security_tests/promptfooconfig.yaml` for red-teaming.
5. **Bandit & pip-audit**: Pure-Python dev/CI tools (`bandit 1.9.4`, `pip-audit 2.10.1`); add to `.github/workflows/ci-cd.yml` (not production `requirements.txt`).
6. **Garak & PyRIT**: Heavy red-teaming suites (require PyTorch/extensive dependencies); evaluate compatibility and keep strictly external/optional so core app dependencies stay minimal.

---

## 6. Baseline Test Report (Pre-Security Implementation)

Executed on branch `feature/ai-security-layer` (commit `ced15b5`) with `GROQ_API_KEY="mock_test_key_for_ci_build"`:

| Check / Feature | Command / Endpoint | Baseline Result | Notes / Timing |
|---|---|---|---|
| **Flake8 Critical Lint** | `flake8 backend api tests --select=E9,F63,F7,F82` | **PASS** (0 errors) | Clean syntax baseline |
| **Smoke Test Suite** | `python tests/test_smoke.py` | **PASS** (5/5 checks) | Import: 114.99s (cold `torch`/`chromadb`), Run: 3.51s, Total: 118.50s |
| **Config Defaults** | `test_config_defaults()` | **PASS** | Validated `Config` defaults |
| **FastAPI & Vercel Entrypoints** | `test_fastapi_instance()` | **PASS** | Both `backend.api.main.app` and `api.index.app` load |
| **Health Endpoint** | `GET /api/health` | **PASS** (200 OK) | 2301.4ms cold call |
| **Stats Endpoint** | `GET /api/stats` | **PASS** (200 OK) | 34.8ms |
| **Paper Listing** | `GET /api/papers` | **PASS** (200 OK) | 23.5ms |
| **Auth Profile & Guest Quota** | `GET /api/auth/me`, `/api/auth/guest-status` | **PASS** (200 OK) | 5.4ms / 5.7ms |
| **Reference Chunk Detector** | `ResearchService.is_reference_chunk()` | **PASS** | Correctly distinguishes bibliography vs content |
| **Analyze Gaps Endpoint** | `POST /api/analyze` | **FAIL** (500 `AttributeError`) | Calls missing `research_service.analyze_gaps` |
| **Security Tests Suite** | `security_tests/` | **NOT PRESENT** | To be created in Phase 6 |

---

## 7. Recommended Phased Implementation Plan

1. **Central Security Config & Structured Audit Logger**: `security_config.py` (Pydantic-validated env parameters) + `audit_logger.py` (JSON-line event logging with secret/PII redaction).
2. **Input, Prompt Injection & PII Guards**: `input_guard.py`, `prompt_injection.py`, `pii_detector.py` (direct/indirect injection scoring, structural delimiters, optional PII masking).
3. **Secure PDF Scanner & Upload Hardening**: `document_scanner.py` (magic bytes, structure/JS/bomb checks, safe UUID/basename filenames, path traversal protection, page limits, size enforcement on batch upload).
4. **RAG, ChromaDB & Cache Isolation**: `retrieval_guard.py` + updates to `chroma_store.py`, `hybrid.py`, `retriever.py`, `research_service.py` (user ownership enforcement, cross-user leakage prevention, user-scoped cache keys, full document+file deletion, safe migration keeping legacy `guest`/`global` access intact for unowned papers).
5. **Auth & FastAPI Endpoint Hardening**: `rate_limiter.py` + updates to `auth.py`, `main.py` (fix Google OAuth verification & password-overwrite takeover, encrypt stored API keys, CORS hardening, per-minute rate limiting, safe error responses, fix `/api/analyze`).
6. **Multi-Agent Least Privilege & Guardrails**: `agent_permissions.py` (role allowlists, tool allowlists, max steps, timeouts, token/API budgets, untrusted inter-agent data sanitization, LangGraph recursion limits).
7. **Output, Citation & Domain Consistency Validation**: `output_validator.py`, `citation_validator.py` + fix `novel_discovery.py` PMFBY word-boundary domain detection + frontend DOM sanitization (`frontend/app.js`) + report XSS/link validation.
8. **Security Test Suite, CI/CD & Documentation**: `security_tests/` (all 10 required attack scenarios + unit tests), Promptfoo config, GitHub Actions `bandit`/`pip-audit`/`security_tests`, `AI_SECURITY_IMPLEMENTATION.md`, `SECURITY_TEST_REPORT.md`.
