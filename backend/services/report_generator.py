# backend/services/report_generator.py

import os
import io
import html
import re
from typing import Dict, Any, List, Optional
from datetime import datetime

def sanitize_for_pdf(text: Any) -> str:
    """
    Replace all unicode typography (curly quotes, dashes, mathematical symbols,
    non-breaking hyphens/spaces, LaTeX formulas) with clean ASCII equivalents that
    render flawlessly in standard ReportLab Helvetica fonts without black box (■) artifacts.
    """
    if text is None:
        return ""
    s = str(text)
    
    # 1. Non-breaking hyphens, soft hyphens, and dashes -> Standard hyphen '-'
    s = s.replace('\u2010', '-')   # Hyphen
    s = s.replace('\u2011', '-')   # Non-breaking hyphen (CRITICAL: was showing as black box ■)
    s = s.replace('\u2012', '-')   # Figure dash
    s = s.replace('\u2013', ' - ') # En dash
    s = s.replace('\u2014', ' -- ')# Em dash
    s = s.replace('\u2015', ' -- ')# Horizontal bar
    s = s.replace('\u2212', '-')   # Minus sign
    s = s.replace('\u00ad', '')    # Soft hyphen
    s = s.replace('\u25a0', '')    # Black square
    s = s.replace('\u25aa', '')    # Black small square
    s = s.replace('\u25cf', '-')   # Black circle
    s = s.replace('\u2022', '-')   # Bullet
    s = s.replace('\u2219', '-')   # Bullet operator
    
    # 2. Curly Quotes & Apostrophes -> Standard quotes
    s = s.replace('\u2018', "'")   # Left single quote
    s = s.replace('\u2019', "'")   # Right single quote
    s = s.replace('\u201a', "'")   # Single low-9 quote
    s = s.replace('\u201b', "'")   # Single high-reversed-9 quote
    s = s.replace('\u201c', '"')   # Left double quote
    s = s.replace('\u201d', '"')   # Right double quote
    s = s.replace('\u201e', '"')   # Double low-9 quote
    s = s.replace('\u201f', '"')   # Double high-reversed-9 quote
    s = s.replace('\u00ab', '"')   # Left-pointing double angle quotation mark
    s = s.replace('\u00bb', '"')   # Right-pointing double angle quotation mark
    s = s.replace('`', "'")
    
    # 3. Spaces (Non-breaking, thin, zero-width)
    s = s.replace('\u00a0', ' ')   # No-break space
    s = s.replace('\u202f', ' ')   # Narrow no-break space
    s = s.replace('\u2009', ' ')   # Thin space
    s = s.replace('\u200a', ' ')   # Hair space
    s = s.replace('\u200b', '')    # Zero-width space
    s = s.replace('\u200c', '')    # Zero-width non-joiner
    s = s.replace('\u200d', '')    # Zero-width joiner
    s = s.replace('\ufeff', '')    # Byte order mark
    
    # 4. Math, Arrows, and Symbols
    s = s.replace('\u00d7', 'x')   # Multiplication sign × -> x
    s = s.replace('\u2248', '~')   # Almost equal ≈ -> ~
    s = s.replace('\u2264', '<=')  # Less than or equal ≤ -> <=
    s = s.replace('\u2265', '>=')  # Greater than or equal ≥ -> >=
    s = s.replace('\u2260', '!=')  # Not equal ≠ -> !=
    s = s.replace('\u2192', '->')  # Right arrow → -> ->
    s = s.replace('\u2190', '<-')  # Left arrow ← -> <-
    s = s.replace('\u21d2', '=>')  # Rightwards double arrow ⇒ -> =>
    s = s.replace('\u2211', 'sum') # N-ary summation
    s = s.replace('\u221a', 'sqrt')# Square root
    s = s.replace('\u221e', 'inf') # Infinity
    s = s.replace('\u00b1', '+/-') # Plus-minus sign
    s = s.replace('\u00b0', ' deg')# Degree sign
    s = s.replace('\u2026', '...') # Horizontal ellipsis
    
    # 5. LaTeX cleanup
    s = re.sub(r'\\\(', '', s)
    s = re.sub(r'\\\)', '', s)
    s = re.sub(r'\$\$', '', s)
    s = re.sub(r'\$', '', s)
    s = re.sub(r'\\text\{([^}]+)\}', r'\1', s)
    s = re.sub(r'\\log', 'log', s)
    s = re.sub(r'\\exp', 'exp', s)
    s = re.sub(r'\\frac\{([^}]+)\}\{([^}]+)\}', r'(\1/\2)', s)
    s = re.sub(r'\\sqrt\{([^}]+)\}', r'sqrt(\1)', s)
    s = re.sub(r'\\sum', 'sum', s)
    s = re.sub(r'\\_', '_', s)
    s = re.sub(r'\{([^}]+)\}', r'\1', s)
    
    return s

def clean_xml_text(text: Any) -> str:
    """Safely sanitize, format links/badges/markdown, and escape text for ReportLab XML Paragraph parser."""
    if text is None:
        return ""
    s = sanitize_for_pdf(text)
    s = html.escape(s, quote=False)
    # Render Markdown links [Title](https://...) cleanly as styled ReportLab hyperlinks
    def _link_repl(m):
        label, url = m.group(1), m.group(2).strip()
        if url.startswith(("https://", "http://")):
            return f'<a href="{url}" color="#2563eb"><u>{label}</u></a>'
        return label
    s = re.sub(r'\[([^\]]+)\]\(([^)]+)\)', _link_repl, s)
    # Colorize evidence classification badges cleanly in PDF headings
    badge_colors = {
        "GREEN": "#059669",
        "BLUE": "#2563eb",
        "YELLOW": "#b45309",
        "ORANGE": "#c2410c",
        "GREY": "#64748b",
        "RED": "#b91c1c",
    }
    for bkey, bhex in badge_colors.items():
        s = re.sub(
            rf'\[({bkey}(?:\s*[:|-][^\]]*|\s*\([^)]*\))?)\]',
            rf'<font color="{bhex}" size="7.5"><b>[\1]</b></font>',
            s,
        )
    s = re.sub(r'\*\*(.+?)\*\*', r'<b>\1</b>', s)
    s = re.sub(r'(?<!\*)\*([^*]+?)\*(?!\*)', r'<i>\1</i>', s)
    return s

class ReportGenerator:
    """
    Generate comprehensive, multi-section academic research reports in Markdown,
    JSON, and professionally styled PDF formats.
    Includes all information generated across tabs (Simplified Summary, Limitations,
    Research Gaps, Novel Discoveries, Improvements, Online Comparison, and Chat Q&A).
    """

    @staticmethod
    def _badge(color: str, classification: str = "") -> str:
        c = (color or "GREY").upper()
        friendly = {
            "EXPLICITLY_STATED": "Source Evidence",
            "DIRECTLY_CALCULATED": "Calculated",
            "REASONABLY_INFERRED": "Inferred",
            "EXTERNAL_LITERATURE_SUPPORTED": "External Literature",
            "PROPOSED_HYPOTHESIS": "Proposed Hypothesis",
            "UNSUPPORTED": "Rejected / Unsupported",
            "INSUFFICIENT_EVIDENCE": "Limited Evidence",
            "INSUFFICIENT_LITERATURE_COVERAGE": "Limited Literature Coverage",
        }
        cls_txt = f": {friendly.get(classification, classification)}" if classification else ""
        return f"[{c}{cls_txt}]"

    def _build_sections_17(
        self,
        analysis: dict,
        paper_id: str,
        simplified_summary: Optional[dict] = None,
        novel_discovery: Optional[dict] = None,
        comparison: Optional[dict] = None,
        qa_history: Optional[List[dict]] = None,
        autonomous_discovery: Optional[dict] = None,
    ) -> Dict[str, Any]:
        """Assemble structured 17-section research report data with evidence color tags."""
        title = analysis.get("title") or paper_id
        domain = (
            (autonomous_discovery and autonomous_discovery.get("domain"))
            or (novel_discovery and novel_discovery.get("domain"))
            or analysis.get("domain")
            or "Academic Research"
        )
        quant = analysis.get("quantitative_analysis") or (autonomous_discovery or {}).get("quantitative_profile") or {}
        solves = (simplified_summary or {}).get("what_it_solves", {}) if isinstance(simplified_summary, dict) else {}
        flowchart = solves.get("flowchart", {}) if isinstance(solves.get("flowchart"), dict) else {}

        explicit = analysis.get("explicit_limitations", [])
        inferred = analysis.get("inferred_limitations", [])
        gaps = analysis.get("research_gaps", [])
        improvements = analysis.get("suggested_improvements", [])
        disc_source = novel_discovery or analysis.get("novel_discoveries", {}) or {}
        all_disc = disc_source.get("all_discoveries", []) if isinstance(disc_source, dict) else []
        auto_disc = autonomous_discovery or {}
        candidates = auto_disc.get("candidate_hypotheses", []) or []
        rejected = auto_disc.get("rejected_hypotheses", []) or []
        disagreements = auto_disc.get("agent_disagreements", []) or []
        verified_bp = auto_disc.get("verified_discovery") or {}

        comp_obj = comparison or {}
        comp_analysis = comp_obj.get("comparison_analysis") or analysis.get("comparison_analysis", "")
        similar_papers = comp_obj.get("similar_papers") or analysis.get("similar_papers", [])
        is_synthetic = bool(analysis.get("is_synthetic_study"))

        sections = {
            "1_executive_summary": {
                "badge": self._badge("GREEN", "EXPLICITLY_STATED" if solves.get("plain_summary") else "REASONABLY_INFERRED"),
                "summary": solves.get("plain_summary") or analysis.get("methodology") or f"Structured evidence analysis of {title} ({domain}).",
                "is_synthetic_study": is_synthetic,
            },
            "2_research_problem": {
                "badge": self._badge("GREEN", "EXPLICITLY_STATED"),
                "problem": flowchart.get("problem") or solves.get("problem") or analysis.get("research_problem") or f"Core domain problem investigated in {title}.",
                "solution": flowchart.get("solution") or solves.get("solution") or analysis.get("methodology") or "See uploaded paper methodology sections.",
                "impact": flowchart.get("impact") or solves.get("impact") or "See quantitative results and ablation comparisons.",
            },
            "3_paper_understanding": {
                "badge": self._badge("GREEN", "EXPLICITLY_STATED"),
                "title": title,
                "domain": domain,
                "study_nature": "Synthetic / Simulated Benchmark Study" if is_synthetic else "Empirical / Theoretical Research Paper",
                "dataset": analysis.get("dataset", quant.get("sample_and_design", {})),
            },
            "4_methodology_analysis": {
                "badge": self._badge("GREEN", "EXPLICITLY_STATED"),
                "methodology": analysis.get("methodology") or "Methodology extracted directly from retrieved chunks.",
                "hyperparameters": quant.get("hyperparameters", {}),
            },
            "5_numerical_and_statistical_analysis": {
                "badge": self._badge("BLUE", "DIRECTLY_CALCULATED"),
                "sample_and_design": quant.get("sample_and_design", {}),
                "metrics_by_type": quant.get("metrics_by_type", {}),
                "statistical_tests": quant.get("statistical_tests", []),
                "ablations": quant.get("ablations", []),
                "verified_calculations": quant.get("verified_calculations", []),
                "rounding_checks": quant.get("rounding_checks", []),
                "simulation_vs_observed_notes": quant.get("simulation_vs_observed_notes", []),
            },
            "6_existing_research_concepts": {
                "badge": self._badge("GREEN", "EXPLICITLY_STATED"),
                "concepts": (auto_disc.get("ontology_graph", {}).get("nodes", []) if isinstance(auto_disc, dict) else []),
                "already_solved": (auto_disc.get("refined_hypothesis", {}) and auto_disc.get("dialogue_transcript", [])[:1]),
            },
            "7_author_stated_limitations": {
                "badge": self._badge("GREEN", "EXPLICITLY_STATED"),
                "items": explicit,
            },
            "8_independently_inferred_limitations": {
                "badge": self._badge("YELLOW", "REASONABLY_INFERRED"),
                "items": inferred,
            },
            "9_research_gap_identification": {
                "badge": self._badge("YELLOW", "REASONABLY_INFERRED"),
                "items": gaps,
            },
            "10_generated_research_hypotheses": {
                "badge": self._badge("ORANGE", "PROPOSED_HYPOTHESIS"),
                "items": candidates if candidates else all_disc,
            },
            "11_cross_domain_concept_combinations": {
                "badge": self._badge("ORANGE", "PROPOSED_HYPOTHESIS"),
                "items": disc_source.get("cross_domain", []) if isinstance(disc_source, dict) else [],
                "combinatorial_lineage": verified_bp.get("combinatorial_lineage", ""),
            },
            "12_literature_comparison": {
                "badge": self._badge("GREEN" if similar_papers else "GREY", comp_obj.get("novelty_status", "INSUFFICIENT_LITERATURE_COVERAGE")),
                "comparison_analysis": comp_analysis,
                "similar_papers": similar_papers,
                "novelty_caveat": comp_obj.get("novelty_caveat", "Absence of retrieved external hits does not prove novelty."),
            },
            "13_critical_review_and_rejected_hypotheses": {
                "badge": self._badge("RED", "UNSUPPORTED"),
                "rejected_hypotheses": rejected,
                "agent_disagreements": disagreements,
                "adversarial_critique": auto_disc.get("adversarial_critique", {}),
            },
            "14_validated_research_opportunities": {
                "badge": self._badge("ORANGE", "PROPOSED_HYPOTHESIS"),
                "verified_blueprint": verified_bp,
                "suggested_improvements": improvements,
                "novelty_status": auto_disc.get("novelty_status", "NOVELTY_NOT_VERIFIED"),
            },
            "15_experimental_roadmap": {
                "badge": self._badge("ORANGE", "PROPOSED_HYPOTHESIS"),
                "blueprint": verified_bp.get("experimental_blueprint", {}),
            },
            "16_risks_and_limitations": {
                "badge": self._badge("YELLOW", "REASONABLY_INFERRED"),
                "notes": quant.get("simulation_vs_observed_notes", []) + (
                    ["This is a synthetic benchmark paper; real-world external generalization remains untested."] if is_synthetic else []
                ),
            },
            "17_references": {
                "badge": self._badge("GREEN" if similar_papers else "GREY", "EXTERNAL_LITERATURE_SUPPORTED" if similar_papers else "INSUFFICIENT_EVIDENCE"),
                "source_paper": {"paper_id": paper_id, "title": title},
                "external_references": similar_papers,
            },
        }
        return sections

    def generate_markdown_report(self, analysis: dict, paper_id: str,
                                 simplified_summary: Optional[dict] = None,
                                 novel_discovery: Optional[dict] = None,
                                 comparison: Optional[dict] = None,
                                 qa_history: Optional[List[dict]] = None,
                                 autonomous_discovery: Optional[dict] = None) -> str:
        """Generate a complete 17-section structured markdown report with color-coded evidence tags."""
        title = analysis.get("title") or paper_id
        domain = (
            (autonomous_discovery and autonomous_discovery.get("domain"))
            or (novel_discovery and novel_discovery.get("domain"))
            or analysis.get("domain")
            or "Academic Research"
        )
        date_str = datetime.now().strftime("%B %d, %Y - %H:%M")
        s17 = self._build_sections_17(
            analysis, paper_id, simplified_summary, novel_discovery, comparison, qa_history, autonomous_discovery
        )

        report = [
            f"# Research Analysis & Gap Report: {title}",
            f"**Paper ID:** `{paper_id}` | **Detected Domain:** {domain}",
            f"*Generated on: {date_str} by ScrutinAI - Research Gap Finder*",
            "\n**Evidence Legend:** `GREEN` Supported by source evidence | `BLUE` Independently calculated | `YELLOW` Reasonable inference | `ORANGE` Proposed hypothesis | `GREY` Unverified / insufficient evidence | `RED` Unsupported or rejected claim",
            "\n---\n",
        ]

        # 1. Executive Summary
        sec1 = s17["1_executive_summary"]
        report.append(f"## 1. Executive Summary {sec1['badge']}\n")
        report.append(f"{sec1['summary']}\n")

        # 2. Research Problem
        sec2 = s17["2_research_problem"]
        report.append(f"## 2. Research Problem {sec2['badge']}\n")
        report.append(f"- **The Problem:** {sec2['problem']}")
        report.append(f"- **The Solution:** {sec2['solution']}")
        report.append(f"- **Reported Impact:** {sec2['impact']}\n")

        # 3. Paper Understanding
        sec3 = s17["3_paper_understanding"]
        report.append(f"## 3. Paper Understanding {sec3['badge']}\n")
        report.append(f"- **Study Classification:** {sec3['study_nature']}")
        if sec3["dataset"]:
            report.append(f"- **Dataset / Sample Context:** {sec3['dataset']}")
        report.append("")

        # 4. Methodology Analysis
        sec4 = s17["4_methodology_analysis"]
        report.append(f"## 4. Methodology Analysis {sec4['badge']}\n")
        report.append(f"{sec4['methodology']}\n")
        if sec4["hyperparameters"]:
            report.append("- **Reported Hyperparameters & Setup:**")
            hp_items = sec4["hyperparameters"]
            if isinstance(hp_items, list):
                for h in hp_items:
                    if isinstance(h, dict):
                        report.append(f"  - {h.get('parameter', 'Parameter')}: `{h.get('raw_text') or h.get('value', '')}` *(Page {h.get('page', '?')})*")
                    else:
                        report.append(f"  - {h}")
            elif isinstance(hp_items, dict):
                for hk, hv in hp_items.items():
                    report.append(f"  - {hk}: `{hv}`")
            report.append("")

        # 5. Numerical & Statistical Analysis
        sec5 = s17["5_numerical_and_statistical_analysis"]
        report.append(f"## 5. Numerical and Statistical Analysis {sec5['badge']}\n")
        if sec5["sample_and_design"]:
            report.append("- **Sample & Experimental Counts:**")
            sd_items = sec5["sample_and_design"]
            if isinstance(sd_items, list):
                for s in sd_items[:8]:
                    if isinstance(s, dict):
                        report.append(f"  - {s.get('field', 'Sample')}: {s.get('raw') or s.get('value', '')} *(Page {s.get('page', '?')})*")
                    else:
                        report.append(f"  - {s}")
            elif isinstance(sd_items, dict):
                for sk, sv in sd_items.items():
                    report.append(f"  - {sk}: {sv}")
        if sec5["metrics_by_type"]:
            report.append("- **Typed Metrics:**")
            for mtype, mlist in (sec5["metrics_by_type"] or {}).items():
                if isinstance(mlist, list) and mlist:
                    vals = []
                    for mv in mlist[:6]:
                        if isinstance(mv, dict):
                            if "mean_surplus" in mv:
                                vals.append(f"{mv.get('condition', '')}: {mv.get('mean_surplus')} ({mv.get('surplus_rate_pct')}%)")
                            elif "model" in mv:
                                vals.append(f"{mv.get('model')}: {mv.get('value')} {mv.get('unit', '')}".strip())
                            else:
                                vals.append(str(mv.get("value", mv)))
                        else:
                            vals.append(str(mv))
                    report.append(f"  - **{mtype}:** {', '.join(vals)}")
        if sec5["statistical_tests"]:
            report.append("- **Confidence Intervals & Significance Tests:**")
            for t in sec5["statistical_tests"]:
                est = t.get("point_estimate") if t.get("point_estimate") is not None else t.get("diff")
                ci = f"[{t.get('ci_low')}, {t.get('ci_high')}]" if t.get("ci_low") is not None else t.get("ci")
                msg = t.get("interpretation") or t.get("explanation") or ""
                report.append(f"  - Estimate {est}, 95% CI {ci}, p={t.get('p_value')} -> {msg}")
        if sec5["ablations"]:
            report.append("- **Ablation Results:**")
            for ab in sec5["ablations"]:
                if isinstance(ab, dict):
                    report.append(f"  - Without `{ab.get('removed_feature', 'feature')}`: MAE {ab.get('resulting_mae')} (+{ab.get('relative_increase_pct')}%) *(Page {ab.get('page', '?')})*")
                else:
                    report.append(f"  - {ab}")
        if sec5["verified_calculations"]:
            report.append("- **Deterministic Python Calculations:**")
            for calc in sec5["verified_calculations"]:
                cname = calc.get("name") or calc.get("metric") or "Calculation"
                cval = calc.get("calculated_value") or calc.get("value") or ""
                report.append(f"  - {cname}: {cval} (`{calc.get('formula', '')}`)")
        if sec5["rounding_checks"]:
            report.append("- **Rounding Consistency Notes:**")
            for rc in sec5["rounding_checks"]:
                report.append(f"  - {rc.get('note')}")
        if not any([sec5["sample_and_design"], sec5["metrics_by_type"], sec5["statistical_tests"], sec5["verified_calculations"]]):
            report.append("*No structured numerical metrics or statistical tables were extracted from this document.*\n")
        else:
            report.append("")

        # 6. Existing Research Concepts
        sec6 = s17["6_existing_research_concepts"]
        report.append(f"## 6. Existing Research Concepts {sec6['badge']}\n")
        if sec6["concepts"]:
            for node in sec6["concepts"][:8]:
                report.append(f"- **{node.get('label', 'Concept')}** ({node.get('type', 'Entity')})")
        else:
            report.append("*Core paper concepts are summarized in Sections 1-4.*")
        report.append("")

        # 7. Author-Stated Limitations
        explicit = s17["7_author_stated_limitations"]["items"]
        report.append(f"## 7. Author-Stated Limitations {s17['7_author_stated_limitations']['badge']}\n")
        if explicit:
            for i, item in enumerate(explicit, 1):
                clean_q = str(item.get("quote") or "").strip().strip('"').strip("'")
                clean_d = str(item.get("description") or "").strip()
                report.append(f"### 7.{i} {item.get('title', 'Explicit Limitation')} *(Page {item.get('page', '?')})*")
                if clean_q:
                    report.append(f"> {clean_q}")
                if clean_d and clean_d != clean_q:
                    report.append(f"\n**Analysis:** {clean_d}\n")
                else:
                    report.append("")
        else:
            report.append("*No explicit author-stated limitations extracted beyond general caveats.*\n")

        # 8. Independently Inferred Limitations
        inferred = s17["8_independently_inferred_limitations"]["items"]
        report.append(f"## 8. Independently Inferred Limitations {s17['8_independently_inferred_limitations']['badge']}\n")
        if inferred:
            for i, item in enumerate(inferred, 1):
                report.append(f"### 8.{i} {item.get('title', 'Inferred Limitation')}")
                if item.get("description"):
                    report.append(f"**Methodological Note:** {item.get('description')}")
                if item.get("reasoning_chain"):
                    for step in item.get("reasoning_chain", []):
                        report.append(f"- {step}")
                report.append("")
        else:
            report.append("*No additional inferred limitations recorded for this session.*\n")

        # 9. Research Gap Identification
        gaps = s17["9_research_gap_identification"]["items"]
        report.append(f"## 9. Research Gap Identification {s17['9_research_gap_identification']['badge']}\n")
        if gaps:
            for i, gap in enumerate(gaps, 1):
                priority = (gap.get("priority") or "MEDIUM").upper()
                report.append(f"### 9.{i} [{priority}] {gap.get('title') or gap.get('description', 'Research Gap')}")
                if gap.get("description"):
                    report.append(f"**Description:** {gap.get('description')}")
                if gap.get("evidence"):
                    report.append(f"**Paper Evidence:** {gap.get('evidence')}")
                report.append("")
        else:
            report.append("*Run Deep Analysis to populate prioritized research gaps.*\n")

        # 10. Generated Research Hypotheses
        hyps = s17["10_generated_research_hypotheses"]["items"]
        report.append(f"## 10. Generated Research Hypotheses {s17['10_generated_research_hypotheses']['badge']}\n")
        if hyps:
            for i, h in enumerate(hyps, 1):
                htitle = h.get("proposed_research_title") or h.get("title") or f"Hypothesis {i}"
                report.append(f"### 10.{i} {htitle} *(Novelty: {h.get('novelty_verification_status', 'NOVELTY_NOT_VERIFIED')})*")
                mech = h.get("expected_mechanism") or h.get("the_core_paradigm") or ""
                if mech:
                    report.append(f"- **Proposed Mechanism:** {mech}")
                if h.get("falsification_criteria"):
                    report.append(f"- **Falsification Criteria:** {h.get('falsification_criteria')}")
                report.append("")
        else:
            report.append("*Run Autonomous Discovery or Novel Insights to populate candidate hypotheses.*\n")

        # 11. Cross-Domain Concept Combinations
        sec11 = s17["11_cross_domain_concept_combinations"]
        report.append(f"## 11. Cross-Domain Concept Combinations {sec11['badge']}\n")
        if sec11["combinatorial_lineage"]:
            report.append(f"- **Combinatorial Formula:** {sec11['combinatorial_lineage']}")
        for item in sec11["items"]:
            report.append(f"- **{item.get('title', 'Cross-Domain Combination')}:** {item.get('the_core_paradigm', '')}")
        if not sec11["combinatorial_lineage"] and not sec11["items"]:
            report.append("*No cross-domain combinations recorded in cache yet.*")
        report.append("")

        # 12. Literature Comparison
        sec12 = s17["12_literature_comparison"]
        report.append(f"## 12. Literature Comparison {sec12['badge']}\n")
        if sec12["similar_papers"]:
            nov_note = sec12["novelty_caveat"] if "absence of retrieved" not in sec12["novelty_caveat"].lower() else "Compared against retrieved verified publications; broader manual citation screening is recommended before claiming field-wide novelty."
            report.append(f"- **Novelty Verification Note:** {nov_note}")
        else:
            report.append(f"- **Novelty Verification Note:** {sec12['novelty_caveat']}")
        if sec12["comparison_analysis"]:
            report.append(f"\n{sec12['comparison_analysis']}\n")
        if sec12["similar_papers"]:
            report.append("### Verified External Publications")
            for p in sec12["similar_papers"]:
                report.append(f"- [{p.get('title', 'Paper')}]({p.get('url', '#')}) ({p.get('year') or 'n.d.'}, DOI: {p.get('doi') or 'N/A'}) — {p.get('verification_status', 'VERIFIED')}")
        report.append("")

        # 13. Critical Review and Rejected Hypotheses
        sec13 = s17["13_critical_review_and_rejected_hypotheses"]
        report.append(f"## 13. Critical Review and Rejected Hypotheses {sec13['badge']}\n")
        if sec13["rejected_hypotheses"]:
            for rj in sec13["rejected_hypotheses"]:
                report.append(f"- **[REJECTED: {rj.get('rejection_category', 'Needs validation')}]** {rj.get('proposed_research_title', '')}: {rj.get('reason', '')}")
        if sec13["agent_disagreements"]:
            report.append("\n**Preserved Agent Disagreements:**")
            for dis in sec13["agent_disagreements"]:
                report.append(f"- {dis.get('challenger', 'Critic')} vs {dis.get('target', 'Actor')} ({dis.get('resolution_status', '')}): {dis.get('objection', '')}")
        if not sec13["rejected_hypotheses"] and not sec13["agent_disagreements"]:
            report.append("*No rejected hypotheses or adversarial disagreements logged yet.*\n")
        else:
            report.append("")

        # 14. Validated Research Opportunities
        sec14 = s17["14_validated_research_opportunities"]
        report.append(f"## 14. Validated Research Opportunities {sec14['badge']}\n")
        if sec14["verified_blueprint"].get("discovery_name"):
            bp = sec14["verified_blueprint"]
            report.append(f"### {bp.get('discovery_name')}")
            report.append(f"- **What the Paper Missed:** {bp.get('what_paper_missed', '')}")
            report.append(f"- **Proposal Summary:** {bp.get('domain_specific_breakthrough_insight', '')}\n")
        for i, imp in enumerate(sec14["suggested_improvements"], 1):
            report.append(f"- **Improvement {i}:** {imp.get('title', '')} — {imp.get('what_to_change', '')}")
        report.append("")

        # 15. Experimental Roadmap
        sec15 = s17["15_experimental_roadmap"]
        report.append(f"## 15. Experimental Roadmap {sec15['badge']}\n")
        eb = sec15["blueprint"] or {}
        if eb:
            report.append(f"- **Phase 1 (Baseline):** {eb.get('phase_1_baseline', '')}")
            report.append(f"- **Phase 2 (Intervention):** {eb.get('phase_2_intervention', '')}")
            report.append(f"- **Phase 3 (Falsification Metric):** {eb.get('phase_3_evaluation_metric', '')}")
        else:
            report.append("- Experimental roadmap populates when Autonomous Discovery is executed.")
        report.append("")

        # 16. Risks and Limitations
        sec16 = s17["16_risks_and_limitations"]
        report.append(f"## 16. Risks and Limitations {sec16['badge']}\n")
        if sec16["notes"]:
            for note in sec16["notes"]:
                if isinstance(note, dict):
                    report.append(f"- {note.get('note', '')} *(Page {note.get('page', '?')})*")
                else:
                    report.append(f"- {note}")
        else:
            report.append("- Hypotheses and inferred directions remain untested prior to empirical experimentation.")
        report.append("")

        # 17. References
        sec17 = s17["17_references"]
        report.append(f"## 17. References {sec17['badge']}\n")
        report.append(f"- **Primary Source Document:** {title} (`{paper_id}`)")
        if sec17["external_references"]:
            for ref in sec17["external_references"]:
                report.append(f"- {ref.get('title', 'External Source')} — {ref.get('url', '')} (DOI: {ref.get('doi') or 'N/A'})")
        else:
            report.append("- **External Literature:** 0 verified external bibliography items linked in this offline/single-paper run.")

        # Optional Interactive Q&A Appendix
        if qa_history:
            valid_qa = [qa for qa in qa_history if isinstance(qa, dict) and qa.get("question") and qa.get("answer")]
            if valid_qa:
                report.append("\n## Appendix: Interactive Research Q&A Sessions\n")
                for i, qa in enumerate(valid_qa, 1):
                    report.append(f"### Q{i}: {qa.get('question', '').strip()}")
                    report.append(f"**Answer:**\n{qa.get('answer', '').strip()}\n")

        report.append("\n---\n*Report generated by ScrutinAI - Research Gap Finder*")
        return "\n".join(report)

    def export_to_json(self, analysis: dict,
                       simplified_summary: Optional[dict] = None,
                       novel_discovery: Optional[dict] = None,
                       comparison: Optional[dict] = None,
                       qa_history: Optional[List[dict]] = None,
                       autonomous_discovery: Optional[dict] = None) -> dict:
        """Export full 17-section evidence-coded analysis as structured JSON while keeping legacy keys."""
        sections_17 = self._build_sections_17(
            analysis=analysis,
            paper_id=analysis.get("paper_id", ""),
            simplified_summary=simplified_summary,
            novel_discovery=novel_discovery,
            comparison=comparison,
            qa_history=qa_history,
            autonomous_discovery=autonomous_discovery,
        )
        return {
            "paper_id": analysis.get("paper_id", ""),
            "title": analysis.get("title", ""),
            "domain": (autonomous_discovery and autonomous_discovery.get("domain")) or (novel_discovery and novel_discovery.get("domain")) or analysis.get("domain", ""),
            "is_synthetic_study": bool(analysis.get("is_synthetic_study")),
            "evidence_legend": {
                "GREEN": "Supported by source evidence",
                "BLUE": "Independently calculated or derived",
                "YELLOW": "Reasonable inference",
                "ORANGE": "Proposed hypothesis",
                "GREY": "Unverified or insufficient evidence",
                "RED": "Unsupported or rejected claim",
            },
            "sections_17": sections_17,
            "simplified_summary": simplified_summary or {},
            "explicit_limitations": analysis.get("explicit_limitations", []),
            "inferred_limitations": analysis.get("inferred_limitations", []),
            "research_gaps": analysis.get("research_gaps", []),
            "quantitative_analysis": analysis.get("quantitative_analysis", {}),
            "novel_discoveries": novel_discovery or analysis.get("novel_discoveries", {}),
            "autonomous_discovery": autonomous_discovery or {},
            "suggested_improvements": analysis.get("suggested_improvements", []),
            "online_comparison": comparison or {
                "comparison_analysis": analysis.get("comparison_analysis", ""),
                "similar_papers": analysis.get("similar_papers", [])
            },
            "qa_history": qa_history or [],
            "generated_at": datetime.now().isoformat()
        }

    def _render_markdown_to_story(self, md_text: str, story: list, styles: dict, colors_dict: dict, max_width: float = 540.0):
        """
        Parses Markdown text (including markdown tables, headings, bold/italic, lists,
        and horizontal rules) into styled ReportLab Flowable objects.
        """
        from reportlab.platypus import Paragraph, Table, TableStyle, Spacer, HRFlowable
        from reportlab.lib.styles import ParagraphStyle
        
        if not md_text:
            return

        lines = md_text.strip().split('\n')
        i = 0
        n = len(lines)
        
        c_primary = colors_dict['primary']
        c_dark = colors_dict['dark']
        c_border = colors_dict['border']
        c_card_bg = colors_dict['card_bg']
        
        body_style = styles['Body_Custom']
        h1_style = styles.get('Heading1_Custom', styles['Heading2_Custom'])
        h2_style = styles['Heading2_Custom']
        h3_style = ParagraphStyle('H3_Custom', parent=h2_style, fontSize=8.8, leading=12, textColor=c_primary, spaceBefore=4, spaceAfter=2)
        bullet_style = ParagraphStyle('Bullet_Custom', parent=body_style, leftIndent=12, firstLineIndent=-8, spaceAfter=2.5)
        quote_style = styles['Quote_Custom']
        
        # Table cell styles
        th_style = ParagraphStyle('TH_Style', fontName='Helvetica-Bold', fontSize=7.5, leading=10, textColor=colors_dict['white'])
        td_style = ParagraphStyle('TD_Style', fontName='Helvetica', fontSize=7.5, leading=10, textColor=c_dark)
        
        while i < n:
            line = lines[i].strip()
            
            # Blank line
            if not line:
                i += 1
                continue
            
            # Horizontal rule
            if line in ['---', '***', '___']:
                story.append(HRFlowable(width="100%", thickness=0.5, color=c_border, spaceBefore=3, spaceAfter=3))
                i += 1
                continue
            
            # Markdown Table detection
            if line.startswith('|') and i + 1 < n and '|---' in lines[i + 1]:
                table_raw_rows = []
                while i < n and lines[i].strip().startswith('|'):
                    row_line = lines[i].strip()
                    # Skip separator line |---|---|
                    if not re.match(r'^\|(\s*[-:]+\s*\|)+$', row_line):
                        cells = [c.strip() for c in row_line.strip('|').split('|')]
                        table_raw_rows.append(cells)
                    i += 1
                
                if table_raw_rows:
                    num_cols = max(len(r) for r in table_raw_rows)
                    norm_rows = []
                    for r_idx, row in enumerate(table_raw_rows):
                        while len(row) < num_cols:
                            row.append('')
                        
                        styled_row = []
                        is_header = (r_idx == 0)
                        for cell in row:
                            cell_text = clean_xml_text(cell)
                            p = Paragraph(cell_text, th_style if is_header else td_style)
                            styled_row.append(p)
                        norm_rows.append(styled_row)
                    
                    # Calculate column widths to fit max_width
                    if num_cols == 2:
                        col_widths = [150, max_width - 150]
                    elif num_cols == 3:
                        col_widths = [120, 180, max_width - 300]
                    elif num_cols == 4:
                        col_widths = [25, 150, 165, max_width - 340]
                    elif num_cols == 5:
                        col_widths = [25, 120, 120, 130, max_width - 395]
                    else:
                        w = max_width / num_cols
                        col_widths = [w] * num_cols
                    
                    t = Table(norm_rows, colWidths=col_widths)
                    t.setStyle(TableStyle([
                        ('BACKGROUND', (0, 0), (-1, 0), c_primary),
                        ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
                        ('VALIGN', (0, 0), (-1, -1), 'TOP'),
                        ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors_dict['white'], c_card_bg]),
                        ('BOX', (0, 0), (-1, -1), 0.75, c_border),
                        ('INNERGRID', (0, 0), (-1, -1), 0.5, c_border),
                        ('TOPPADDING', (0, 0), (-1, -1), 4),
                        ('BOTTOMPADDING', (0, 0), (-1, -1), 4),
                        ('LEFTPADDING', (0, 0), (-1, -1), 5),
                        ('RIGHTPADDING', (0, 0), (-1, -1), 5),
                    ]))
                    story.append(t)
                    story.append(Spacer(1, 4))
                continue
            
            # Headings
            if line.startswith('#### '):
                h_text = clean_xml_text(line[5:].strip())
                story.append(Paragraph(h_text, h3_style))
                i += 1
                continue
            elif line.startswith('### '):
                h_text = clean_xml_text(line[4:].strip())
                story.append(Paragraph(h_text, h2_style))
                i += 1
                continue
            elif line.startswith('## '):
                h_text = clean_xml_text(line[3:].strip())
                story.append(Paragraph(h_text, h1_style))
                i += 1
                continue
            elif line.startswith('# '):
                h_text = clean_xml_text(line[2:].strip())
                story.append(Paragraph(h_text, h1_style))
                i += 1
                continue

            # Bullet / Numbered lists (require whitespace after marker so **bold** / *italic* lines stay intact!)
            bullet_match = re.match(r'^(\d+\.|[-*•])\s+(.*)', line)
            if bullet_match:
                prefix = bullet_match.group(1)
                content = bullet_match.group(2)
                bullet_sym = '&bull; ' if prefix in ['-', '*', '•'] else f'{prefix} '
                p_text = f"{bullet_sym}{clean_xml_text(content)}"
                story.append(Paragraph(p_text, bullet_style))
                i += 1
                continue

            # Blockquotes (strip extra outer quotes to avoid ""..."" wrapping)
            if line.startswith('>'):
                q_raw = line.lstrip('>').strip().strip('"').strip("'")
                q_text = clean_xml_text(q_raw)
                story.append(Paragraph(f"\"{q_text}\"", quote_style))
                i += 1
                continue
            
            # Regular paragraph text
            p_text = clean_xml_text(line)
            story.append(Paragraph(p_text, body_style))
            i += 1

    def generate_pdf_report(self, analysis: dict, paper_id: str,
                            simplified_summary: Optional[dict] = None,
                            novel_discovery: Optional[dict] = None,
                            comparison: Optional[dict] = None,
                            qa_history: Optional[List[dict]] = None,
                            autonomous_discovery: Optional[dict] = None) -> bytes:
        """
        Generate a publication-grade, fully styled 17-section academic critique PDF.
        Features zero black-box Unicode defects (■), evidence color badges, and clean tables.
        """
        md_content = self.generate_markdown_report(
            analysis=analysis,
            paper_id=paper_id,
            simplified_summary=simplified_summary,
            novel_discovery=novel_discovery,
            comparison=comparison,
            qa_history=qa_history,
            autonomous_discovery=autonomous_discovery,
        )
        from reportlab.lib.pagesizes import letter
        from reportlab.lib import colors
        from reportlab.platypus import SimpleDocTemplate, Paragraph, Table, TableStyle, Spacer, HRFlowable
        from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
        
        buffer = io.BytesIO()
        
        # Standard Letter Page (612 x 792 pt). Usable width with 36pt margins = 540 pt.
        max_printable_width = 540.0
        doc = SimpleDocTemplate(
            buffer,
            pagesize=letter,
            leftMargin=36,
            rightMargin=36,
            topMargin=36,
            bottomMargin=36
        )
        
        styles = getSampleStyleSheet()
        
        # Professional Academic Color Palette
        c_primary = colors.HexColor("#1e3a8a")     # Deep Navy
        c_accent = colors.HexColor("#2563eb")      # Indigo Blue
        c_dark = colors.HexColor("#0f172a")        # Dark Slate Text
        c_muted = colors.HexColor("#475569")       # Slate Muted
        c_card_bg = colors.HexColor("#f8fafc")     # Light Slate BG
        c_border = colors.HexColor("#cbd5e1")      # Slate Border
        c_high_text = colors.HexColor("#b91c1c")   # Crimson Red
        c_green = colors.HexColor("#059669")       # Emerald Green
        c_white = colors.HexColor("#ffffff")
        
        colors_dict = {
            'primary': c_primary,
            'accent': c_accent,
            'dark': c_dark,
            'muted': c_muted,
            'card_bg': c_card_bg,
            'border': c_border,
            'high_text': c_high_text,
            'green': c_green,
            'white': c_white
        }
        
        # Typography Styles
        title_style = ParagraphStyle(
            'DocTitle',
            parent=styles['Normal'],
            fontName='Helvetica-Bold',
            fontSize=16,
            leading=20,
            textColor=c_primary,
            spaceAfter=3
        )
        
        subtitle_style = ParagraphStyle(
            'DocSubtitle',
            parent=styles['Normal'],
            fontName='Helvetica',
            fontSize=8.5,
            leading=12,
            textColor=c_muted,
            spaceAfter=8
        )
        
        h1_style = ParagraphStyle(
            'Heading1_Custom',
            parent=styles['Heading1'],
            fontName='Helvetica-Bold',
            fontSize=11.5,
            leading=15,
            textColor=c_primary,
            spaceBefore=10,
            spaceAfter=5,
            keepWithNext=True
        )
        
        h2_style = ParagraphStyle(
            'Heading2_Custom',
            parent=styles['Heading2'],
            fontName='Helvetica-Bold',
            fontSize=9.5,
            leading=13,
            textColor=c_dark,
            spaceBefore=6,
            spaceAfter=3,
            keepWithNext=True
        )
        
        body_style = ParagraphStyle(
            'Body_Custom',
            parent=styles['Normal'],
            fontName='Helvetica',
            fontSize=8.5,
            leading=12,
            textColor=c_dark,
            spaceAfter=3
        )
        
        quote_style = ParagraphStyle(
            'Quote_Custom',
            parent=styles['Normal'],
            fontName='Helvetica-Oblique',
            fontSize=8,
            leading=11,
            textColor=colors.HexColor("#334155"),
            leftIndent=10,
            spaceAfter=3
        )
        
        styles_dict = {
            'Body_Custom': body_style,
            'Heading1_Custom': h1_style,
            'Heading2_Custom': h2_style,
            'Quote_Custom': quote_style
        }
        
        story = []
        
        # Document Header
        title = analysis.get("title") or paper_id
        domain = (novel_discovery and novel_discovery.get("domain")) or analysis.get("domain") or "Academic Research"
        date_str = datetime.now().strftime("%B %d, %Y - %H:%M")
        
        story.append(Paragraph(clean_xml_text(title), title_style))
        story.append(Paragraph(f"<b>Paper ID:</b> {clean_xml_text(paper_id)} &nbsp;|&nbsp; <b>Domain:</b> {clean_xml_text(domain)} &nbsp;|&nbsp; <b>Generated:</b> {clean_xml_text(date_str)}", subtitle_style))
        story.append(HRFlowable(width="100%", thickness=1.5, color=c_primary, spaceBefore=2, spaceAfter=8))
        
        # 1. Executive Summary (Simplified Breakdown)
        if simplified_summary:
            solves = simplified_summary.get("what_it_solves", {})
            flowchart = solves.get("flowchart", {}) if isinstance(solves.get("flowchart"), dict) else {}
            
            story.append(Paragraph("1. Executive Summary (Simplified Breakdown)", h1_style))
            if solves.get("plain_summary"):
                story.append(Paragraph(clean_xml_text(solves["plain_summary"]), body_style))
                story.append(Spacer(1, 4))
            
            prob_txt = flowchart.get("problem") or solves.get("problem") or "Existing studies and systems in this field encounter constraints that limit accuracy and scalability."
            sol_txt = flowchart.get("solution") or solves.get("solution") or "The authors introduce a dedicated framework to evaluate and overcome these challenges."
            imp_txt = flowchart.get("impact") or solves.get("impact") or "Empirical findings demonstrate measurable advances over previous baselines."
            
            flow_data = [
                [
                    Paragraph("<b>THE PROBLEM</b>", ParagraphStyle('P1', fontName='Helvetica-Bold', fontSize=8, textColor=c_high_text)),
                    Paragraph("<b>THE SOLUTION</b>", ParagraphStyle('P2', fontName='Helvetica-Bold', fontSize=8, textColor=c_accent)),
                    Paragraph("<b>REAL-WORLD IMPACT</b>", ParagraphStyle('P3', fontName='Helvetica-Bold', fontSize=8, textColor=c_green))
                ],
                [
                    Paragraph(clean_xml_text(prob_txt), body_style),
                    Paragraph(clean_xml_text(sol_txt), body_style),
                    Paragraph(clean_xml_text(imp_txt), body_style)
                ]
            ]
            flow_table = Table(flow_data, colWidths=[175, 175, 190])
            flow_table.setStyle(TableStyle([
                ('BACKGROUND', (0,0), (-1,-1), c_card_bg),
                ('BOX', (0,0), (-1,-1), 1, c_border),
                ('INNERGRID', (0,0), (-1,-1), 0.5, c_border),
                ('TOPPADDING', (0,0), (-1,-1), 5),
                ('BOTTOMPADDING', (0,0), (-1,-1), 5),
                ('LEFTPADDING', (0,0), (-1,-1), 6),
                ('RIGHTPADDING', (0,0), (-1,-1), 6),
            ]))
            story.append(flow_table)
            story.append(Spacer(1, 6))

        # Render 17-section evidence-coded report body cleanly without duplicating Section 1 or the footer
        start_marker = "## 2." if simplified_summary else "## 1."
        body_start = md_content.find(start_marker)
        if body_start == -1:
            body_start = md_content.find("## 1.")
        md_sections = md_content[body_start:] if body_start != -1 else md_content
        md_sections = re.sub(r"\n---\n\*Report generated by ScrutinAI.*$", "", md_sections, flags=re.DOTALL).strip()
        self._render_markdown_to_story(md_sections, story, styles_dict, colors_dict, max_printable_width)
        story.append(Spacer(1, 4))

        # Footer
        story.append(HRFlowable(width="100%", thickness=1, color=c_border, spaceBefore=8, spaceAfter=4))
        story.append(Paragraph("<i>Report generated autonomously by ScrutinAI - Research Gap Finder (Elite Academic Discovery Assistant)</i>", subtitle_style))
        
        # Build PDF Document
        doc.build(story)
        pdf_bytes = buffer.getvalue()
        buffer.close()
        return pdf_bytes