"""Comprehensive regression & feature tests for ScrutinAI Research Intelligence Upgrade (Phases 2-7)."""

import json
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from backend.analysis.autonomous_discovery_engine import AutonomousDiscoveryEngine
from backend.analysis.evidence_verifier import evidence_verifier
from backend.analysis.external_researcher import ExternalResearcher
from backend.analysis.gap_detector import GapDetector
from backend.analysis.online_comparator import OnlineComparator
from backend.analysis.quantitative_engine import (
    check_rounding_consistency,
    compute_mae,
    compute_mse,
    compute_percentage_improvement,
    compute_relative_reduction,
    compute_rmse,
    compute_wape,
    interpret_confidence_interval,
    interpret_non_significant_comparison,
    quantitative_engine,
)
from backend.document.splitter import DocumentSplitter
from backend.evaluation.benchmark_evaluator import BenchmarkEvaluator
from backend.models.evidence import (
    EvidenceClassification,
    EvidenceColor,
    NoveltyClassification,
)
from backend.retrieval.hybrid import HybridRetriever
from backend.security.output_validator import output_guard
from backend.services.report_generator import ReportGenerator


def test_deterministic_calculators_and_statistical_rules():
    assert compute_mae([10, 12], [12, 10]) == 2.0
    assert compute_mse([10, 12], [12, 10]) == 4.0
    assert compute_rmse([10, 12], [12, 10]) == 2.0
    assert round(compute_wape([90, 90], [100, 100]), 2) == 10.0

    assert round(compute_percentage_improvement(14.2, 10.6), 2) == 25.35
    assert round(compute_relative_reduction(15.0, 12.2), 2) == 18.67
    assert round(compute_relative_reduction(15.0, 11.1), 2) == 26.0

    sig = interpret_confidence_interval(-2.8, -4.6, -1.0, p_value=0.003)
    assert sig["crosses_zero"] is False
    assert sig["statistically_significant"] is True

    non_sig = interpret_non_significant_comparison(0.20, event_count=13, outcome_name="stockout frequency")
    assert non_sig["statistically_significant"] is False
    assert "equivalence" in non_sig["explanation"].lower()

    round_note = check_rounding_consistency(18.67, 18.4, label="F vs U surplus")
    assert round_note["status"] == "ROUNDING_DIFFERENCE"


def test_quantitative_profile_extraction():
    chunks = [
        {
            "text": (
                "Evaluated across 240 hall-days and 28,800 meal transactions across 4 dining halls. "
                "Gradient-boosted tree uses 300 trees, max depth 3, learning rate 0.04. "
                "Test MAE: seasonal-naive 14.2 meals, boosted tree 10.6 meals. Test WAPE: seasonal-naive 10.8%, boosted tree 8.1%. "
                "U mean surplus 15.0 meals (10.0%), F mean surplus 12.2 meals (8.1%, unrounded reduction 18.4%), "
                "FP mean surplus 11.1 meals (7.4%, unrounded reduction 26.1%). "
                "F vs U: -2.8 (95% CI [-4.6, -1.0], p = 0.003). "
                "FP vs U: -3.9 (95% CI [-5.7, -2.1], p < 0.001). "
                "FP vs F: -1.1 (95% CI [-2.8, 0.6], p = 0.20). Stockouts p = 0.84. "
                "Ablation: removing sales lags raises MAE to 13.4 (+26.4%), menu ablation 12.1 (+14.2%), weather 11.0 (+3.8%). "
                "Simulated +2 and +6 buffer rules were simulated sensitivity checks, not observed randomized outcomes. "
                "All data are synthetic."
            ),
            "metadata": {"page_number": 2, "chunk_type": "table", "has_numbers": True},
        }
    ]
    profile = quantitative_engine.extract_quantitative_profile(chunks)
    hp_map = {h["parameter"]: h["value"] for h in profile["hyperparameters"]}
    assert hp_map["trees"] == "300"
    assert hp_map["max_depth"] == "3"
    assert hp_map["learning_rate"] == "0.04"
    assert len(profile["statistical_tests"]) >= 2
    assert any(t.get("crosses_zero") for t in profile["statistical_tests"])
    assert len(profile["ablations"]) == 3
    assert len(profile["rounding_checks"]) >= 1
    assert profile["simulation_vs_observed_notes"]


def test_section_and_table_aware_splitter_and_evidence_verifier():
    splitter = DocumentSplitter(chunk_size=400, chunk_overlap=50)
    paper = {
        "paper_id": "dining_1",
        "file_name": "dining.pdf",
        "title": "Dining Study",
        "user_id": "u1",
        "is_synthetic_study": True,
        "total_pages": 1,
        "pages": [
            {
                "page_number": 1,
                "content": (
                    "## 1. Results Table\n"
                    "Model | Test MAE | Test WAPE\n"
                    "Seasonal-naive | 14.2 | 10.8%\n"
                    "Gradient-boosted tree | 10.6 | 8.1%\n\n"
                    "Limitations: The dataset is entirely synthetic and limited to 4 fictional halls.\n"
                ),
            }
        ],
    }
    chunks = splitter.split_document(paper)
    assert any(c["metadata"]["chunk_type"] == "table" for c in chunks)
    assert any(c["metadata"]["has_numbers"] for c in chunks)
    assert all(c["metadata"]["is_synthetic_study"] for c in chunks)

    verified = evidence_verifier.verify_claim_against_chunks(
        claim_text="Gradient-boosted tree achieved MAE 10.6 and WAPE 8.1%.",
        supporting_passage="Gradient-boosted tree | 10.6 | 8.1%",
        chunks=chunks,
        claimed_classification=EvidenceClassification.EXPLICITLY_STATED,
    )
    assert verified.evidence_classification == EvidenceClassification.EXPLICITLY_STATED
    assert verified.status_color == EvidenceColor.GREEN.value

    unsupported = evidence_verifier.verify_claim_against_chunks(
        claim_text="Deep transformer achieved 99.9% accuracy on 50,000 hospital patients.",
        supporting_passage="Transformer hospital patients 99.9%",
        chunks=chunks,
    )
    assert unsupported.evidence_classification == EvidenceClassification.UNSUPPORTED
    assert unsupported.status_color == EvidenceColor.RED.value

    flags = evidence_verifier.detect_synthetic_benchmark_claims(
        "This study reports real-world hospital trial outcomes.", "All data in this benchmark are synthetic."
    )
    assert flags
    assert not output_guard.check_domain_consistency(
        "PMFBY crop insurance indemnity farmers kharif yield", "LLM attention transformer retrieval", detected_domain="Agricultural Economics & Crop Insurance"
    )


def test_langgraph_cyclic_debate_and_deduplication(monkeypatch):
    engine = AutonomousDiscoveryEngine()
    calls = {"n": 0}
    responses = [
        json.dumps({
            "nodes": [{"id": "n1", "label": "Safety Buffer", "type": "Mechanism"}],
            "edges": [{"source": "n1", "target": "n1", "relation": "constrains"}],
            "core_axiom": "Fixed buffer optimization.",
            "already_solved_in_paper": ["Fixed +4 meal safety buffer"],
            "implicit_assumptions": ["Static tail variance"],
            "structural_contradictions": ["Surplus vs stockouts"],
            "unexplored_dimensions": ["Conformal safety margins"],
        }),
        json.dumps({
            "candidate_permutations": [
                {"name": "Conformal Buffer Policy", "combination_axis": "Limitation A + Existing technique B", "combination": "Tail variance x Conformal bounds", "mechanism_sketch": "Dynamic conformal quantile safety margins.", "novelty_score": 8, "logic_score": 9},
                {"name": "Conformal Buffer Policy Copy", "combination_axis": "Limitation A + Existing technique B", "combination": "Tail variance x Conformal bounds", "mechanism_sketch": "Dynamic conformal quantile safety margins.", "novelty_score": 8, "logic_score": 8},
                {"name": "Staff Override Feature Loop", "combination_axis": "Experimental observation A + Mathematical technique B", "combination": "Override logs x Multi-objective feedback", "mechanism_sketch": "Captures structured kitchen override rationale as lagged exogenous signal.", "novelty_score": 9, "logic_score": 8},
            ],
            "hypothesis_name": "Conformal Buffer Policy",
            "core_concept": "Dynamic conformal safety margins.",
            "theoretical_foundation": "Finite-sample prediction intervals bound stockout rate.",
            "why_unseen_in_paper_or_single_llm": "Paper kept fixed +4 buffer.",
            "expected_gain": "Balances surplus and stockouts.",
        }),
        json.dumps({
            "novelty_verdict": "PARTIAL_OVERLAP",
            "overlap_evidence": "Future work already named prediction intervals.",
            "logical_soundness": "REQUIRES_REFINEMENT",
            "requires_pivot": True,
            "rejection_category": "Duplicate of existing concept",
            "falsification_risk": "Moderate",
            "primary_objection": "Needs coupling to override feedback.",
            "vulnerabilities": ["Overlap with RQ1"],
            "required_defense": "Couple conformal quantiles with override constraints.",
        }),
        json.dumps({
            "pivot_executed": True,
            "refined_title": "Override-Coupled Conformal Buffer Scheduler",
            "structural_adjustments": "Added kitchen override feedback and explicit stockout ceiling <= 5%.",
            "hardened_mechanism": "Conformal intervals conditioned on kitchen override flags.",
            "falsification_mitigation": "Falsified if Pareto-dominated by fixed +4 buffer.",
        }),
        json.dumps({
            "novelty_verdict": "GENUINELY_NOVEL",
            "overlap_evidence": "Closed-loop override conditioning extends beyond future work listing.",
            "logical_soundness": "SOUND",
            "requires_pivot": False,
            "primary_objection": "Requires logged override categories during deployment.",
            "vulnerabilities": ["Override logging sparsity"],
            "required_defense": "Track logged vs unlogged baseline.",
        }),
        json.dumps({
            "discovery_name": "Override-Coupled Conformal Buffer Scheduler",
            "mechanism_label": "Core Combinatorial Mechanism",
            "domain_specific_breakthrough_insight": "Testable conformal safety policy conditioned on overrides.",
            "what_paper_missed": "Paper tested only static +2/+4/+6 rules.",
            "combinatorial_lineage": "Static Buffer x Conformal + Override Feedback",
            "core_mechanism_details": "• Step 1: Fit conformal intervals\n• Step 2: Condition on overrides",
            "experimental_blueprint": {"phase_1_baseline": "Fixed +4", "phase_2_intervention": "Conformal override", "phase_3_evaluation_metric": "Surplus & stockout CI"},
            "real_world_application": "Pre-deployment simulation study.",
        }),
    ]

    def _fake_llm(prompt, **kwargs):
        out = responses[min(calls["n"], len(responses) - 1)]
        calls["n"] += 1
        return out

    monkeypatch.setattr(engine.llm, "generate", _fake_llm)
    res = engine.run_discovery_pipeline(
        paper_id="test_debate",
        title="Dining Forecasting",
        domain="Operations",
        text_chunks=["Fixed +4 buffer meal forecasting with synthetic data."],
        user_id="eval_user",
        deep_debate=True,
    )
    assert res["status"] == "success"
    assert res["evidence_classification"] == EvidenceClassification.PROPOSED_HYPOTHESIS.value
    assert res["evidence_color"] == EvidenceColor.ORANGE.value
    assert "critical_review_reeval" in res["debate_trace"]
    assert res["revision_count"] == 1
    assert len(res["rejected_hypotheses"]) >= 1
    assert len(res["agent_disagreements"]) >= 1
    # Semantic deduplication merged the near-identical first two candidates (leaving 2 unique hypotheses)
    assert len(res["candidate_hypotheses"]) == 2


def test_external_publication_verification_and_no_fake_fallback(monkeypatch):
    researcher = ExternalResearcher()
    # Disabled synthetic fallback must return empty list instead of fake papers
    assert researcher._generate_scholarly_fallback("meal forecasting", "Operations") == []

    # Mock Crossref + OpenAlex + arXiv responses safely
    monkeypatch.setattr(
        researcher,
        "_fetch_json",
        lambda url, timeout=4.0: (
            {
                "results": [
                    {
                        "title": "Demand Forecasting for Campus Food Services",
                        "doi": "https://doi.org/10.1000/test123",
                        "publication_year": 2024,
                        "authorships": [{"author": {"display_name": "Jane Doe"}}],
                        "primary_location": {"source": {"display_name": "Journal of Operations"}, "landing_page_url": "https://doi.org/10.1000/test123"},
                        "abstract_inverted_index": {"Campus": [0], "meal": [1], "forecasting": [2]},
                    }
                ]
            }
            if "openalex.org" in url
            else {}
        ),
    )
    monkeypatch.setattr(researcher, "_fetch_text", lambda url, timeout=4.0: "")

    verified_hits = researcher.search_authoritative_sources("campus meal forecasting", domain="Operations")
    assert len(verified_hits) == 1
    assert verified_hits[0]["verification_status"] == "VERIFIED"
    assert verified_hits[0]["doi"] == "10.1000/test123"
    assert verified_hits[0]["authors"] == ["Jane Doe"]

    part = researcher.verify_publications(
        verified_hits + [{"title": "Unverified Random Blog", "url": "https://evil.example.com/x", "source": "web"}]
    )
    assert part["verified_count"] == 1
    assert part["unverified_count"] == 1

    # OnlineComparator returns INSUFFICIENT_LITERATURE_COVERAGE when empty (never proves novelty)
    comp = OnlineComparator()
    monkeypatch.setattr(comp.external_researcher, "search_external", lambda q, domain="": [])
    out = comp.find_similar_research("My Paper", "Text", domain="Operations", include_llm_analysis=False)
    assert out["total_found"] == 0
    assert out["novelty_status"] == NoveltyClassification.INSUFFICIENT_LITERATURE_COVERAGE.value


def test_gap_detector_and_hybrid_query_routing():
    gd = GapDetector()
    assert len(gd.gap_categories) == 12
    assert "Ethical or Safety Gap" in gd.gap_categories
    assert HybridRetriever.classify_query_intent("What were the test MAE and WAPE hyperparameters?") == "numerical"
    assert HybridRetriever.classify_query_intent("What are five limitations of this synthetic study?") == "limitation"


def test_17_section_report_generator_markdown_json_pdf():
    rg = ReportGenerator()
    analysis = {
        "paper_id": "p_test",
        "title": "Synthetic Dining Study",
        "domain": "Operations",
        "is_synthetic_study": True,
        "methodology": "Gradient-boosted tree with 300 trees, max depth 3, lr 0.04.",
        "explicit_limitations": [{"title": "Synthetic Data", "page": 1, "quote": "All data are synthetic.", "description": "Fictional halls."}],
        "inferred_limitations": [{"title": "Small Cluster Count", "description": "4 halls limit power.", "reasoning_chain": ["Only 4 clusters."]}],
        "research_gaps": [{"priority": "HIGH", "title": "Adaptive Safety Buffers", "description": "Test dynamic buffers.", "evidence": "Page 4"}],
        "quantitative_analysis": {"sample_and_design": {"hall_days": 240}, "metrics_by_type": {"MAE": [14.2, 10.6], "WAPE": [10.8, 8.1]}},
    }
    md = rg.generate_markdown_report(analysis, paper_id="p_test")
    for heading in ["## 1. Executive Summary", "## 5. Numerical and Statistical Analysis", "## 7. Author-Stated Limitations", "## 13. Critical Review and Rejected Hypotheses", "## 17. References"]:
        assert heading in md
    assert "[GREEN" in md and "[BLUE" in md and "[GREY" in md
    assert "{'field'" not in md

    # Verify clean XML rendering: bold labels, links, badges, and quotes never break into raw *Label:** or ""quote""
    from backend.services.report_generator import clean_xml_text
    assert "<a href=" in clean_xml_text("[Study A](https://doi.org/10.1000/test)")
    assert "<b>Analysis:</b>" in clean_xml_text("**Analysis:** Neat output")
    assert "*Analysis:**" not in clean_xml_text("**Analysis:** Neat output")

    exported = rg.export_to_json(analysis)
    assert "sections_17" in exported
    assert len(exported["sections_17"]) == 17

    pdf_bytes = rg.generate_pdf_report(
        analysis,
        paper_id="p_test",
        simplified_summary={"what_it_solves": {"plain_summary": "Summary", "problem": "P", "solution": "S", "impact": "I"}},
        comparison={"similar_papers": [{"title": "Related Work", "url": "https://doi.org/10.1000/x", "year": 2024, "doi": "10.1000/x"}], "comparison_analysis": "**Context**\nText"},
    )
    assert pdf_bytes.startswith(b"%PDF-") and len(pdf_bytes) > 1500
    import io, pypdf
    extracted = "\n".join(p.extract_text() or "" for p in pypdf.PdfReader(io.BytesIO(pdf_bytes)).pages)
    assert "*Analysis:**" not in extracted
    assert "*Context**" not in extracted
    assert '""All data are synthetic.""' not in extracted


def test_answer_question_handles_simulation_notes_without_join_typeerror(tmp_path):
    from types import SimpleNamespace
    from backend.services.research_service import ResearchService

    svc = ResearchService.__new__(ResearchService)
    svc.cache_dir = tmp_path
    svc._paper_analyses = {}
    svc._simplified_summaries = {}
    svc._novel_discoveries = {}
    svc._comparisons = {}
    svc._qa_caches = {}
    svc._chat_histories = {}
    svc._novel_discovery = SimpleNamespace(detect_domain=lambda t, title="": "Operations Research")

    chunks = [
        {
            "id": "sim_c1",
            "text": "All data are synthetic. A +2/+6 buffer sensitivity analysis showed simulated stockouts changed from 5 to 9; these are simulations, not observed randomized outcomes.",
            "metadata": {"paper_id": "sim_paper", "title": "Sim Study", "page_number": 4, "total_pages": 5, "user_id": "guest", "has_numbers": True},
        }
    ]
    svc.vectorstore = SimpleNamespace(
        get_paper_chunks=lambda pid, user_id=None, limit=None: chunks,
        paper_exists_for_other_user=lambda pid, user_id=None: False,
        search_with_filter=lambda q, filter_dict, top_k=15, user_id=None: chunks,
    )
    svc.embedder = SimpleNamespace(embed_text=lambda t: [0.1])
    svc.llm = SimpleNamespace(generate=lambda prompt, **kw: "These buffer results are simulated sensitivity analyses, not observed outcomes [Page 4].")

    res = svc.answer_question("Are the buffer results observed or simulated?", paper_id="sim_paper", user_id="guest")
    assert res["success"] is True
    assert "simulated" in res["answer"].lower()


def test_isolated_100_point_gold_benchmark():
    evaluator = BenchmarkEvaluator(project_root=ROOT_DIR)
    res = evaluator.run_isolated_benchmark(use_offline_llm_fallback=True)
    assert res["status"] == "success"
    assert res["paper_ingested"] is True
    sc = res["scorecard"]
    assert sc["red_flags_triggered"] == []
    assert sc["total_score"] >= 90.0, f"Benchmark below 90: {sc}"
