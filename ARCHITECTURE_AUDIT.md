# ScrutinAI — Phase 1 Complete Codebase Audit

**Audit Date:** 2026-12-18  
**Branch:** `feat/research-intelligence-upgrade` (branched cleanly from `main` at `9d36776`)  
**Benchmark Inputs Located:** `ScrutinAI_Test_Research_Paper.pdf` (5 pages, synthetic university dining-hall study) and `ScrutinAI_Evaluator_Gold_Answer_Key.pdf` (3 pages, separate gold key)  
**Scope:** Full architectural & accuracy audit prior to Phase 2–8 incremental implementation. Zero runtime application files were modified during Phase 1.

---

## 1. End-to-End Execution Flow (Current Implementation)

1. **Ingestion (`POST /api/upload`, `POST /api/upload/extracted`)**:
   - [backend/api/main.py](backend/api/main.py) validates PDF header/active content via `document_scanner` and enforces size/page bounds.
   - [backend/document/loader.py](backend/document/loader.py) extracts page text via `pypdf` (`page.extract_text()`), sanitizes PDF metadata, and computes SHA-256 hash.
   - [backend/document/splitter.py](backend/document/splitter.py) splits each page with LangChain `RecursiveCharacterTextSplitter` (`chunk_size=512`, `chunk_overlap=50`).
   - [backend/core/embeddings.py](backend/core/embeddings.py) embeds chunks using `sentence-transformers/all-MiniLM-L6-v2` locally, falling back to deterministic 384-d n-gram hashing (`DeterministicEmbedder`) in serverless environments.
   - [backend/vectorstore/chroma_store.py](backend/vectorstore/chroma_store.py) stores chunks in SQLite (`LightweightVectorStore` with Chroma-compatible `.collection` adapter), scoped by `user_id` and `file_hash`.

2. **Interactive Q&A (`POST /api/qa`, `/api/ask`, `/ask`)**:
   - [backend/services/research_service.py](backend/services/research_service.py) (`answer_question`) validates query via `InputGuard`, checks user-scoped `qa_cache`, embeds query, retrieves chunks (`vectorstore.search_with_filter` for single papers; `vectorstore.search` across workspace), applies `RetrievalGuard`, optionally invokes `ExternalResearcher` for comparison keywords, runs `LLMService.generate` (`Groq` + `ChatGroq` fallback), and checks response via `OutputGuard` and `CitationValidator`.

3. **Deep Analysis, Summary, Metrics & Export**:
   - `GET /api/papers/{id}/analysis` → [backend/services/paper_analyzer.py](backend/services/paper_analyzer.py) calls `NovelDiscovery.detect_domain` → `OnlineComparator.find_similar_research` → single exhaustive markdown prompt → regex parsers (`_parse_explicit_limitations`, `_parse_inferred_limitations`, `_parse_research_gaps`, `_parse_suggested_improvements`) → `NovelDiscovery.discover_elite_audit`.
   - `GET /api/papers/{id}/simplified-summary` → JSON LLM summary with fallback derivation from `get_paper_analysis`.
   - `GET /api/papers/{id}/metrics` & `/citations` → [backend/analysis/metrics_extractor.py](backend/analysis/metrics_extractor.py) & [backend/analysis/citation_network.py](backend/analysis/citation_network.py).
   - `GET /api/papers/{id}/export/{pdf|markdown|json}` → [backend/services/report_generator.py](backend/services/report_generator.py).

4. **Two Separate Multi-Agent Workflows**:
   - **`POST /api/analyze` (`analyze_gaps`)** → [backend/agents/research_agent.py](backend/agents/research_agent.py): Uses LangGraph `StateGraph` (`understand_query` → `retrieve_evidence` → `analyze_papers` → `detect_gaps` → `critic` ⇄ `retrieve_evidence` → `generate_response`) with `HybridRetriever` (`70%` vector + `30%` BM25) and `AgentSecurityController`.
   - **`GET /api/papers/{id}/autonomous-discovery`** → [backend/analysis/autonomous_discovery_engine.py](backend/analysis/autonomous_discovery_engine.py): Sequential Python execution of 5 prompt stages (`ConceptMapper` → `IdeaTheorist` → `PeerReferee` → `SelfCorrectionLead` → `BlueprintArchitect`), **not** connected to `ResearchAgent`'s LangGraph `StateGraph` or `HybridRetriever`.

5. **Security Layer (`backend/security/`)**:
   - Five-layer defense is active and tested (63/63 passing in `security_tests/`): `input_guard`, `prompt_injection`, `document_scanner`, `retrieval_guard`, `agent_permissions`, `rate_limiter`, `pii_detector`, `output_validator`, `citation_validator`, `audit_logger`.

---

## 2. Exact Root Causes of Observed Research Inaccuracies

| Inaccuracy / Symptom | Exact File & Line Evidence | Technical Root Cause |
| :--- | :--- | :--- |
| **Fabricated author limitations & generic AI vulnerabilities** | `backend/services/paper_analyzer.py:227-234`, `281-291` | `_parse_explicit_limitations` and `_parse_inferred_limitations` hardcode synthetic fallback limitations (with invented quotes like `"Evaluation in {title} is constrained to the reported datasets."`) whenever LLM markdown formatting drifts, and mix single-pass LLM prose with no claim-to-passage verification. |
| **Orphaned structured evidence & reasoning modules** | `backend/models/evidence.py:1-46`, `backend/analysis/reasoning_engine.py:1-248` | Structured `EvidenceType`, `Source`, `Evidence`, `Finding`, and `AnalysisReport` Pydantic schemas exist in `backend/models/evidence.py`, but **zero** main endpoints (`research_service.py`, `paper_analyzer.py`, `autonomous_discovery_engine.py`, `report_generator.py`) actually instantiate or enforce them. |
| **Domain drift & non-synthetic mislabeling outside agriculture** | `backend/security/output_validator.py:94-114`, `backend/analysis/novel_discovery.py:23-95` | `OutputGuard.check_domain_consistency` only guards `PMFBY`/crop-insurance vs AI jargon (`_AGRI_INSURANCE_SIGNALS`). Any other domain (e.g., synthetic food-waste dining halls, economics, clinical studies) lacks synthetic-study / domain-consistency / simulation-vs-observed guards. |
| **Fabricated "Related Publications" & fake search URLs** | `backend/analysis/external_researcher.py:159-186` | When DDGS/Tavily fails or returns `<2` results, `_generate_scholarly_fallback()` **synthesizes fake academic paper titles** (*"Empirical Foundations and Methodological Advances in..."*) paired with generic search query URLs and passes them into `OnlineComparator` and exported reports without marking them unverified or querying Crossref/OpenAlex/arXiv/Semantic Scholar APIs for DOIs. |
| **"World-first" / unverified novelty claims** | `backend/analysis/novel_discovery.py:152-154`, `autonomous_discovery_engine.py:17-33`, `research_service.py:1032-1042` | `get_novel_discovery` uses `include_llm_analysis=False` snippets (often synthetic fallback links) and emits `"New to the World"` headers without Crossref/OpenAlex/arXiv/Semantic Scholar novelty verification, overlap classification, or semantic hypothesis deduplication. |
| **Missing model hyperparameters & numerical/table recall in Q&A** | `backend/document/splitter.py:12-30`, `backend/services/research_service.py:604-618` | 1) `DocumentSplitter` uses 512-char naive splitting with zero table preservation or section-heading tracking (`section_heading` is absent from chunk metadata).<br>2) `answer_question` bypasses `HybridRetriever` on single papers (`self.vectorstore.search_with_filter` only — **no BM25 keyword leg!**). Under serverless `DeterministicEmbedder` (hashing n-grams), numeric queries (`"300 trees"`, `"learning rate 0.04"`, `"p = 0.84"`, `"WAPE"`) suffer poor semantic recall without BM25 + numerical/table chunk routing. |
| **Statistical & calculation errors** | `backend/analysis/statistical_analyzer.py:29-119`, `metrics_extractor.py:10-73`, `research_service.py:1563-1570` | 1) `MetricsExtractor` only grabs raw `%` tokens and hardcoded AI benchmarks (`GPQA`, `MMLU`), ignoring `MAE`, `RMSE`, `WAPE`, CIs, p-values, hyperparameters, and sample sizes.<br>2) `StatisticalAnalyzer` computes mean/std across **all heterogeneous `%` values mixed together** and checks `abs(x - mean) > mean + 2*std_dev` (buggy threshold).<br>3) `get_paper_metrics` fabricates gap priority counts (`max(2, ... else 3)`).<br>4) Zero Python utilities exist to verify `(baseline - new)/baseline`, CI zero-crossing significance, or rounded-vs-unrounded table differences. |
| **Un-reconciled 1-pass "5 Agents" & zero rejection/debate loop** | `backend/analysis/autonomous_discovery_engine.py:95-210`, `backend/agents/research_agent.py:312-326` | `AutonomousDiscoveryEngine` has a linear 1-pass pipeline: Agent 3 (`PeerReferee`) never re-evaluates Agent 4's revision, cannot *reject* unsupported hypotheses cleanly out of validated outputs (still returns a forced hero breakthrough with heuristic score), and does not deduplicate hypotheses. Meanwhile `ResearchAgent` (`StateGraph`) only loops back to `retrieve_evidence` on substring `"not enough evidence"` and truncates to `[:3]` chunks per paper. |
| **Missing evaluation source code** | `backend/evaluation/` | Only compiled `.pyc` artifacts exist under `backend/evaluation/__pycache__/`; there is no runnable `.py` evaluation or benchmark pipeline in the repository. |
| **Basic 7-section report without evidence colors/ledger** | `backend/services/report_generator.py:108-296` | Exports only 7 sections with no structured numerical/statistical tables, no claim-evidence classifications (`EXPLICITLY_STATED`..`UNSUPPORTED`), no `GREEN/BLUE/YELLOW/ORANGE/GREY/RED` badges, no rejected-hypothesis section, and no verified DOI/URL reference table. |

---

## 3. Compatibility & Deployment Constraints to Preserve

1. **Vercel 250 MB Bundle & Zero-PyTorch Runtime**: Keep [requirements.txt](requirements.txt) lightweight (`pypdf`, `fastapi`, `langchain`, `langgraph`, `rank-bm25`, `pydantic`, `reportlab`, `groq`). All new utilities (table extraction, statistical calculations, Crossref/OpenAlex/Semantic Scholar/arXiv HTTP verification via `urllib.request`, claim verification, LangGraph debate graph) must use standard library / already-installed lightweight dependencies (`re`, `math`, `statistics`, `json`, `urllib`, `pydantic`, `langgraph`).
2. **Serverless 60s Execution Budget**: Preserve `max_tokens` / `timeout_seconds` budgeting and `Config.IS_SERVERLESS` guards added on `main` (`9d36776`).
3. **Strict Multi-Tenant Workspace Isolation & Security**: Preserve `user_id` isolation across Chroma/SQLite, `RetrievalGuard`, `InputGuard`, `OutputGuard`, `CitationValidator`, `AgentSecurityController`, `GuestQuotaTracker`, and `UserWorkspaceStore`.
4. **API Backward Compatibility**: Keep all existing route paths, request models, auth headers, and top-level response fields working for `frontend/app.js` and `tests/test_smoke.py` while adding backward-compatible enriched fields (`evidence_claims`, `quantitative_analysis`, `statistical_checks`, `rejected_hypotheses`, `novelty_status`, `evidence_color_legend`, etc.).

---

## 4. Phase 2–8 Incremental Implementation Plan Summary

- **Phase 2 — Evidence, Table-Aware Extraction & Security Preservation**: Upgrade `loader.py` & `splitter.py` (section headings, table block extraction, numeric/metric metadata) + upgrade `backend/models/evidence.py` with `EvidenceClassification` (`EXPLICITLY_STATED`, `DIRECTLY_CALCULATED`, `REASONABLY_INFERRED`, `EXTERNAL_LITERATURE_SUPPORTED`, `PROPOSED_HYPOTHESIS`, `UNSUPPORTED`), color tags (`GREEN`..`RED`), deterministic `EvidenceVerifier`, claim registry, and separate strictly verified Author-Stated vs ScrutinAI-Inferred limitation pipelines (removing fake fallback quotes).
- **Phase 3 — Deterministic Numerical & Statistical Reasoning Engine**: Build reusable Python utilities (`quantitative_engine.py`) for `MAE`, `MSE`, `RMSE`, `WAPE`, relative/percentage reduction, absolute difference, CI zero-crossing significance checks, p-value/power/non-significance distinction (`p = 0.84` != equivalence), subgroup/simulation flags, structured extraction of hyperparameters/ablations/CIs, and rounded-vs-unrounded consistency verification (`18.7%` vs `18.4%`, `26.0%` vs `26.1%`). Fix `metrics_extractor.py` & `statistical_analyzer.py` & remove fabricated `get_paper_metrics` counts.
- **Phase 4 — Upgraded 5-Agent LangGraph Workflow with Bounded Debate & Rejection**: Unify `AutonomousDiscoveryEngine` & `ResearchAgent` around a typed LangGraph `StateGraph` (`Agent 1 Evidence Extraction` → `Agent 2 Concept & Literature Mapping` → `Agent 3 Hypothesis Generation` → `Agent 4 Critical Review & Falsification` → conditional decision `[reject / revise / accept]` → bounded `max 1–2` revision loop back to Agent 3 & Agent 4 re-evaluation → `Agent 5 Final Synthesis`), bounded combinatorial concept generator, semantic hypothesis deduplication, explicit rejection categories & preserved disagreements, while keeping `<44s` serverless budget compliance!
- **Phase 5 — Real External Publication & Novelty Verification**: Replace fake fallback bibliography generation in `external_researcher.py` with authoritative API queries (`Crossref`, `OpenAlex`, `Semantic Scholar`, `arXiv`) preserving title, authors, year, venue, DOI, verified URL, and abstract; exclude unverified records cleanly as `UNVERIFIED`; classify novelty strictly with `EXISTING_CONCEPT_IDENTIFIED`..`INSUFFICIENT_LITERATURE_COVERAGE` (banning unsupported `"world-first"` labels).
- **Phase 6 — Hybrid RAG, Numerical Q&A, & 17-Section Report Upgrade**: Wire `HybridRetriever` (70% vector + 30% BM25 + section/table/numeric query-specific boosting) into `answer_question` and `PaperAnalyzer`, add deterministic calculation assistance + `"The provided paper does not contain sufficient evidence to answer this question."` abstention, distinguish reported experimental parameters from missing raw training data, and upgrade `report_generator.py` to generate the full 17-section color-coded Markdown/JSON/PDF report.
- **Phase 7 — Evaluation & 100-Point Gold-Key Benchmark (`backend/evaluation/`)**: Implement clean, isolated `backend/evaluation/` modules + benchmark runner evaluating `ScrutinAI_Test_Research_Paper.pdf` against `ScrutinAI_Evaluator_Gold_Answer_Key.pdf` across all 7 weighted rubric dimensions (`20+20+15+15+15+10+5 = 100`), rounding integrity, red-flag hallucination penalties, and non-leaky isolation. Add comprehensive unit, integration, and security regression tests.
- **Phase 8 — Full Validation & Final Report**: Run unit, integration, regression, security (`security_tests/`), smoke (`tests/test_smoke.py`), Flake8/Bandit, and the isolated benchmark evaluation, aiming for `>= 90%` deterministic benchmark accuracy cleanly documented.

---

## 5. Post-Upgrade Architecture & Verified Results Summary

All Phases 2–8 have been implemented on `feat/research-intelligence-upgrade`:
- **Evidence & Guardrails**: Added section/table-aware chunking (`backend/document/splitter.py`), `is_synthetic_study` tagging (`backend/document/loader.py`), deterministic claim-to-chunk verification & color classification (`backend/analysis/evidence_verifier.py`, `backend/models/evidence.py`), expanded domain/synthetic-study drift detection (`backend/security/output_validator.py`), full-document authorization overrides for whole-paper analyzers (`backend/security/retrieval_guard.py`, `backend/services/research_service.py`), and removal of fabricated limitations/fallbacks (`backend/services/paper_analyzer.py`, `backend/analysis/novel_discovery.py`).
- **Deterministic Quantitative & Statistical Engine**: Built `backend/analysis/quantitative_engine.py` with chronological page reassembly, pure-Python calculators (`MAE`, `MSE`, `RMSE`, `WAPE`, relative/percentage improvement, absolute difference), CI zero-crossing & low-power non-significance interpreters, and rounded-vs-unrounded consistency verification (`18.7% vs 18.4%`, `26.0% vs 26.1%`), wired into `metrics_extractor.py`, `statistical_analyzer.py`, `paper_analyzer.py`, and `research_service.py`.
- **LangGraph Cyclic Debate & 12 Gap Categories**: Upgraded `AutonomousDiscoveryEngine` (`backend/analysis/autonomous_discovery_engine.py`) to execute a compiled `StateGraph` (`evidence_extraction` → `hypothesis_generation` → `critical_review` ⇄ `hypothesis_revision` → `final_synthesis`) with 7 combinatorial axes, Jaccard semantic deduplication, 17-field hypotheses, mandatory `HypothesisRejectionCategory` tracking, and preserved agent disagreements (`backend/agents/research_agent.py`, `backend/analysis/gap_detector.py`, `backend/security/agent_permissions.py`).
- **Authoritative Publication Verification & Novelty Verifier**: Replaced `_generate_scholarly_fallback()` (`backend/analysis/external_researcher.py`) with `https`-only `http.client.HTTPSConnection` queries to OpenAlex, Crossref, arXiv, and Semantic Scholar, `VERIFIED`/`UNVERIFIED` partitioning, and 6-level `NoveltyClassification` in `online_comparator.py`.
- **Query-Intent Hybrid RAG & 17-Section Color-Coded Reports**: Added query-intent table/numeric/section routing in `backend/retrieval/hybrid.py`, quantitative context injection + abstention guidance in `research_service.py` (`answer_question`), and unified 17-section color-coded Markdown/JSON/PDF generation in `backend/services/report_generator.py`.
- **Verified Checks**:
  - `flake8 backend api tests security_tests --count --select=E9,F63,F7,F82`: `0` issues.
  - `bandit -r backend api -ll -ii`: `No issues identified.`
  - `python tests/test_smoke.py`: all `5` smoke checks passed.
  - `python -m backend.evaluation.run_benchmark`: `100.0 / 100.0` (`red_flags_triggered: []`, RAG retrieval `5/5` passed at `17.98 ms` average latency).
  - `pytest tests security_tests -v`: `76 passed` (`0` failed).
