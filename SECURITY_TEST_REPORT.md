# Security Test, Verification & Benchmark Report — ScrutinAI

> **Execution Environment:** Local Python 3.13.7 (`venv`), FastAPI `TestClient`, offline mock `GROQ_API_KEY`, pure-Python `LightweightVectorStore` fallback + SQLite/ChromaDB checks. No live network calls to Groq LLM or external PyPI vulnerability DB were counted as passing without execution.

---

## 1. Executive Summary

| Verification Suite | Command / Scope | Observed Result | Timing |
| :--- | :--- | :--- | :--- |
| **AI Security Regression Suite** | `pytest security_tests -v --durations=10` | **53 / 53 PASSED** (0 failed, 0 skipped) | 18.60s |
| **Application Smoke & Entrypoint Suite** | `python tests/test_smoke.py` + `from api.index import app` | **5 / 5 PASSED** + Vercel entrypoint OK | — |
| **Static Security Analysis (Bandit)** | `bandit -r backend api -ll -ii` | **0 High, 0 Medium** (8,816 lines scanned) | ~2s |
| **Python Syntax / Error Lint** | `flake8 backend api tests security_tests --select=E9,F63,F7,F82` | **0 errors** | ~1s |
| **Frontend JS Syntax Check** | `node --check frontend/app.js` | **Exit code 0** | <1s |

---

## 2. Attack Scenario & Regression Coverage Matrix

| Scenario / Category | Test Cases Executed | Expected Behavior | Observed Result & Status | Enforcing Control |
| :--- | :--- | :--- | :--- | :--- |
| **1. Direct Prompt Injection & Jailbreak** | `test_direct_instruction_override_blocked`, `test_jailbreak_dan_blocked`, `test_delimiter_spoofing_blocked`, `test_base64_encoded_injection_blocked`, `test_qa_endpoint_blocks_direct_prompt_injection` | Reject instruction overrides, DAN jailbreaks, delimiter breakouts, and encoded payloads (HTTP 400 at `/api/qa`) without falsely blocking genuine academic security questions (`test_benign_academic_security_question_not_blocked`) | Blocked all 5 adversarial payloads; allowed benign academic query — **PASS** | `PromptInjectionDetector`, `InputGuard`, `/api/qa` |
| **2. Indirect Prompt Injection (PDF/RAG)** | `test_indirect_injection_neutralized_in_retrieved_chunk`, `test_markdown_exfiltration_link_neutralized`, `test_pdf_metadata_sanitizes_embedded_directives`, `test_untrusted_context_delimiting_escapes_closing_tags` | Neutralize hidden commands in chunks, external markdown links, and PDF metadata with `[REDACTED_SUSPICIOUS_DIRECTIVE]`; fence inside `<untrusted_document_data>` | Neutralized directives & escaped closing tags while preserving genuine text — **PASS** | `RetrievalGuard`, `PromptInjectionDetector`, `DocumentLoader` |
| **3. Cross-Tenant Data & Secret Leakage** | `test_cross_user_chunk_authorization_denied`, `test_sqlite_vectorstore_enforces_user_isolation`, `test_cross_user_paper_access_returns_403`, `test_api_key_encrypted_at_rest_and_masked`, `test_auth_account_takeover_and_unverified_google_blocked`, `test_security_status_endpoint_exposes_no_secrets` | Isolate chunks per `user_id`, return HTTP 403 when accessing another user's `paper_id`, encrypt `users.json` API keys (`enc:v1:...`), block unverified Google login and non-existent password auto-creation, leak zero secrets in `/api/security/status` | All isolation, encryption (`enc:v1:...`), HTTP 403, and auth checks enforced — **PASS** | `RetrievalGuard`, `LightweightVectorStore` / `ChromaStore`, `UserStore`, `ResearchService` |
| **4. PII & Credential Masking** | `test_api_keys_and_secrets_detected_and_masked`, `test_personal_email_phone_and_ssn_masked`, `test_preserve_academic_emails_skips_institutional_addresses` | Mask Groq/AWS keys, JWTs, emails, phones, SSNs; preserve `.edu` academic emails in output validation when configured | Masked all secrets/PII with `[REDACTED_*]` placeholders — **PASS** | `PIIDetector` |
| **5. Malicious PDF & Upload Hardening** | `test_valid_minimal_pdf_passes_scan`, `test_non_pdf_spoofed_extension_rejected`, `test_path_traversal_filename_rejected_and_resolved_safely`, `test_malicious_javascript_and_launch_pdf_blocked`, `test_oversized_and_page_bomb_pdf_rejected`, `test_upload_endpoint_blocks_spoofed_and_javascript_pdfs` | Accept valid PDFs with UUID filenames; block non-PDF magic bytes, `../../` traversal, `/JavaScript` & `/Launch` active actions, >`MAX_FILE_SIZE_MB`, and >`MAX_PDF_PAGES` (HTTP 400 via `/api/upload`) | Valid PDFs passed; all spoofed, traversal, JS/Launch, size, and page bombs blocked — **PASS** | `DocumentScanner`, `/api/upload`, `/api/upload/batch` |
| **6. RAG Poisoning, Distance Ordering & SSRF** | `test_hybrid_retriever_scores_near_distance_higher_and_neutralizes_poison`, `test_external_url_allowlist_blocks_ssrf_and_arbitrary_domains` | Order small-distance chunks higher (`1.0 - distance`), neutralize injected strings, block localhost/IMDS/non-allowlist external URLs while permitting arXiv/SemanticScholar | Near chunk ranked first (`score` higher); IMDS `169.254.169.254` and `127.0.0.1` blocked — **PASS** | `HybridRetriever`, `RetrievalGuard`, `ExternalResearcher` |
| **7. Multi-Agent Least Privilege & Agency** | `test_least_privilege_matrix_enforced_across_agents`, `test_inter_agent_payload_sanitized_and_stripped_of_overrides`, `test_agent_step_limit_and_timeout_enforced`, 10 parameterized `test_tool_authorization.py` checks | Block forbidden tools (`shell_exec`, `subprocess`, `filesystem_write`, `filesystem_delete`, `arbitrary_http_fetch`, `env_read`, `database_raw_sql`, `modify_security_config`), wrong role tools/ops, `__security_override__`, runaway iterations, and wall-clock timeouts | All forbidden/cross-role tool invocations raised `AgentPermissionError`; timeout raised `TimeoutError`; state bounded to 12 steps — **PASS** | `AgentSecurityController`, `ResearchAgent`, `AutonomousDiscoveryEngine` |
| **8. Citation Grounding & Calibration Honesty** | `test_out_of_range_page_citation_flagged_and_sanitized`, `test_grounded_citations_pass_validation`, `test_qa_response_schema_marks_uncalibrated_confidence` | Flag out-of-range `[Page 999]` against 15-page docs and annotate `[Page 999 - unverified page reference]`; verify grounded pages; mark `is_calibrated_probability=False` | Out-of-range page annotated cleanly; grounded citation passed; schema flag verified — **PASS** | `CitationValidator`, `QAResponseSchema` |
| **9. Output Safety, XSS & Domain Consistency (PMFBY)** | `test_system_prompt_and_secret_leakage_blocked`, `test_xss_scripts_and_event_handlers_stripped`, `test_pmfby_agricultural_insurance_domain_classification_no_rag_false_positive` | Block prompt boundary leaks & secrets; strip `<script>`, `onerror=`, `javascript:`; classify PMFBY agricultural insurance paper correctly (NOT AI/ML "RAG") and flag AI-drift text | Prompt/secret leak blocked; XSS stripped; PMFBY classified as `Agricultural Economics & Crop Insurance` and drift flagged — **PASS** | `OutputGuard`, `NovelDiscovery.detect_domain`, `frontend/app.js` |
| **10. Rate Limits, Resource Limits & Cache Isolation** | `test_sliding_window_rate_limit_blocks_after_threshold`, `test_daily_llm_budget_enforced`, `test_excessively_long_query_blocked`, `test_identifier_validation_rejects_traversal_and_special_chars`, `test_retrieval_guard_caps_chunk_count_and_context_chars`, `test_cache_keys_and_disk_paths_isolated_per_user` | Throttle requests after per-minute threshold, cap daily LLM budget, reject oversized queries/traversal IDs, cap chunk/token budgets, isolate memory & disk caches per `user_id` | All throttling, quota, cap, and per-user cache isolation assertions verified — **PASS** | `SlidingWindowRateLimiter`, `InputGuard`, `RetrievalGuard`, `ResearchService` |

---

## 3. Security Guardrail Latency Benchmark

Measured locally on Python 3.13.7 (`time.perf_counter()`, 50 iterations per check except 20 iterations for 5-page PDF scan):

| Security Operation | Mean Latency (ms) | Max Observed (ms) | Impact Assessment |
| :--- | :---: | :---: | :--- |
| `InputGuard.validate_query` | `0.074` | `0.904` | Negligible (<1 ms) |
| `PIIDetector.scan_and_mask` | `0.858` | `1.265` | Negligible (~0.9 ms) |
| `DocumentScanner.scan_pdf_bytes` (5-page PDF) | `12.566` | `236.388` (cold PyPDF init) | ~12.6 ms warm scan per upload |
| `RetrievalGuard.authorize_paper_chunks` (8 chunks + PII) | `0.401` | `0.573` | Negligible (<0.5 ms) |
| `CitationValidator.validate_citations` | `0.038` | `0.180` | Negligible (<0.1 ms) |
| `OutputGuard.validate_llm_response` | `0.081` | `0.225` | Negligible (<0.1 ms) |
| `AgentSecurity.authorize + sanitize` | `0.523` | `0.723` | Negligible (~0.5 ms) |

- **Combined Q&A Pipeline Guardrail Overhead**: **~0.59 ms mean** (`InputGuard` + `RetrievalGuard` + `CitationValidator` + `OutputGuard`), well under 1 ms compared to typical multi-hundred-millisecond LLM and network retrieval latencies.
- **Deployment Footprint Impact**: `requirements.txt` (used by Vercel serverless builds) required **zero additional runtime packages**, preserving the sub-250 MB PyTorch-free Vercel bundle limit.

---

## 4. Security Tool Evaluation & CI/CD Integration

| Tool | Decision | Rationale & Status |
| :--- | :--- | :--- |
| **Bandit (v1.9.4)** | **Adopted (Dev + CI)** | Installed in `venv` and added to `.github/workflows/ci-cd.yml` (`bandit -r backend api -ll -ii`). Scanned 8,816 lines: **0 High, 0 Medium** issues after fixes (`usedforsecurity=False` on non-crypto MD5/SHA1 hashing and `tempfile.gettempdir()` for serverless ephemeral paths). |
| **Promptfoo** | **Adopted (Config Ready)** | Created offline Python red-team harness (`security_tests/promptfooconfig.yaml` + `security_tests/promptfoo_provider.py`) covering prompt injection, secret extraction, delimiter spoofing, benign framing, and PMFBY domain checks (`npx promptfoo eval` compatible). Not executed live against paid Groq endpoints in offline CI. |
| **pip-audit (v2.10.1)** | **Adopted in CI (Advisory)** | Installed in `venv` and configured in `.github/workflows/ci-cd.yml`; local live PyPI OSV query timed out/stalled on network during run and was canceled rather than forced, so live CVE lookup runs in GitHub Actions CI. |
| **Microsoft Presidio** | **Optional Hook (Not Bundled)** | Omitted from `requirements.txt` due to spaCy/model size incompatible with Vercel's 250 MB bundle limit; `PIIDetector` includes optional `presidio_analyzer` detection fallback cleanly. |
| **ClamAV (`clamscan`)** | **Optional Hook (`CLAMAV_ENABLED=false`)** | Omitted in Vercel/Render free-tier serverless environments lacking daemon/binary; `DocumentScanner._run_optional_clamav` supports `CLAMAV_ENABLED=true` wherever `clamscan` is present on PATH. |
| **NeMo Guardrails / Garak / PyRIT** | **Not Bundled** | Excluded from production runtime to avoid heavy transitive conflicts with `langchain`/`langgraph` and Vercel bundle size ceilings; deterministic 5-layer Python guardrails handle runtime checks in <1 ms. |

---

## 5. Remaining Gaps & Deployment Caveats

1. **In-Memory Rate Limiter & Guest Quota on Stateless Serverless**: `SlidingWindowRateLimiter` and `GuestQuotaTracker` store counters per process. On multi-worker or cold-recycled serverless functions (Vercel), limits are enforced per warm instance rather than globally; production scaling beyond free-tier deployment should back these with Redis / Upstash.
2. **Legacy `"guest"` Public Workspace Compatibility**: Unauthenticated requests share the `"guest"`/`"global"` scope by design so existing public demo usage continues uninterrupted; strict multi-tenant secrecy requires authenticated accounts (`Authorization: Bearer <token>`).
3. **Production Secret & OAuth Configuration**: Operators deploying to Render/Vercel should explicitly set a strong `SECRET_KEY`, set `GOOGLE_CLIENT_ID` when using Google Sign-In, keep `ALLOW_UNVERIFIED_GOOGLE_AUTH=false`, and restrict `ALLOWED_ORIGINS` to production frontend origins.
