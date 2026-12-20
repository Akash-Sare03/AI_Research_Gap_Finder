from typing import List, Dict, Any, Optional
import json
import re
from ..core.llm import LLMService
from ..models.evidence import EvidenceClassification, EvidenceColor


class GapDetector:
    """Detect structured, evidence-grounded research gaps across papers."""

    def __init__(self):
        self.llm = LLMService()

        self.gap_categories = [
            "Methodological Gap",
            "Theoretical Gap",
            "Experimental Gap",
            "Dataset Gap",
            "Evaluation Gap",
            "Generalization Gap",
            "Reproducibility Gap",
            "Cross-domain Research Opportunity",
            "Optimization Opportunity",
            "Practical Deployment Gap",
            "Human-in-the-loop Opportunity",
            "Ethical or Safety Gap",
        ]

    @staticmethod
    def _token_jaccard(text_a: str, text_b: str) -> float:
        a = set(re.findall(r"[a-z0-9]{3,}", (text_a or "").lower()))
        b = set(re.findall(r"[a-z0-9]{3,}", (text_b or "").lower()))
        if not a or not b:
            return 0.0
        return len(a & b) / max(1, len(a | b))

    def detect_gaps(self, papers_analysis: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Detect research gaps from paper analysis without inventing unsupported gaps."""
        if not papers_analysis:
            return []

        prompt = self._build_gap_prompt(papers_analysis)

        try:
            response = self.llm.generate(prompt, temperature=0.2)
            raw_gaps = self._parse_gap_response(response)
            deduped: List[Dict[str, Any]] = []

            for gap in raw_gaps:
                desc = gap.get("description", "")
                if any(self._token_jaccard(desc, existing.get("description", "")) >= 0.65 for existing in deduped):
                    continue
                evidence = self._find_evidence(gap, papers_analysis)
                gap["evidence"] = evidence
                gap["confidence"] = self._assess_confidence(gap, papers_analysis)
                gap["evidence_classification"] = (
                    EvidenceClassification.REASONABLY_INFERRED.value
                    if evidence
                    else EvidenceClassification.INSUFFICIENT_EVIDENCE.value
                )
                gap["evidence_color"] = (
                    EvidenceColor.YELLOW.value if evidence else EvidenceColor.GREY.value
                )
                gap.setdefault("gap_description", desc)
                gap.setdefault("paper_evidence", evidence[0]["text"] if evidence else "Limited direct chunk match; treat cautiously.")
                gap.setdefault("related_literature", "Requires external literature verification before claiming field-wide novelty.")
                gap.setdefault("why_it_matters", gap.get("reasoning", ""))
                gap.setdefault("proposed_research_question", f"How can {desc[:120]} be addressed empirically?")
                gap.setdefault("proposed_hypothesis", gap.get("potential_direction", ""))
                gap.setdefault("experimental_methodology", "Controlled comparison against the source paper's reported baseline.")
                gap.setdefault("expected_contribution", gap.get("potential_direction", ""))
                gap.setdefault("feasibility", "Moderate — requires domain-matched dataset and baseline replication.")
                gap.setdefault("remaining_uncertainties", "Unverified externally; empirical outcome unknown prior to testing.")
                deduped.append(gap)

            return deduped
        except Exception as e:
            print(f"Error detecting gaps: {e}")
            return []

    def _build_gap_prompt(self, papers_analysis: List[Dict[str, Any]]) -> str:
        """Build structured prompt for gap detection across the 12 standardized categories."""
        prompt = """You are an AI research analyst analyzing research papers to identify genuine, evidence-grounded research gaps.
Do NOT force every category if the paper has no evidence for it. Do NOT invent unsupported claims.

        ## Paper Analyses:
        """

        for analysis in papers_analysis:
            prompt += f"""
            Paper: {analysis.get('paper_id', 'Unknown')}
            Explicit Limitations: {analysis.get('explicit_limitations', [])}
            Inferred Limitations: {analysis.get('inferred_limitations', [])}
            Methodology: {analysis.get('methodology', 'Not specified')}
            Dataset: {analysis.get('dataset', 'Not specified')}
            """

        prompt += """
        ## Task:
        Identify genuine research gaps grounded in the analysis above. Choose ONLY categories supported by evidence:
        1. Methodological Gap
        2. Theoretical Gap
        3. Experimental Gap
        4. Dataset Gap
        5. Evaluation Gap
        6. Generalization Gap
        7. Reproducibility Gap
        8. Cross-domain Research Opportunity
        9. Optimization Opportunity
        10. Practical Deployment Gap
        11. Human-in-the-loop Opportunity
        12. Ethical or Safety Gap

        Format each gap cleanly:
        GAP: [concise description]
        CATEGORY: [one of the 12 categories]
        WHY_IT_MATTERS: [importance]
        RESEARCH_QUESTION: [concrete testable question]
        HYPOTHESIS: [proposed hypothesis]
        METHODOLOGY: [experimental methodology]
        FEASIBILITY: [Low/Medium/High and why]
        UNCERTAINTIES: [remaining uncertainties]
        REASONING: [evidence-backed reasoning]
        CONFIDENCE: [low/medium/high]
        DIRECTION: [proposed research direction]
        """

        return prompt

    def _parse_gap_response(self, response: str) -> List[Dict[str, Any]]:
        """Parse LLM response into structured gaps."""
        gaps = []
        lines = response.strip().split('\n')

        current_gap: Dict[str, Any] = {}
        for raw_line in lines:
            line = raw_line.strip()
            if line.startswith('GAP:'):
                if current_gap:
                    gaps.append(current_gap)
                current_gap = {'description': line.replace('GAP:', '').strip()}
            elif line.startswith('CATEGORY:') and current_gap:
                current_gap['category'] = line.replace('CATEGORY:', '').strip()
            elif line.startswith('WHY_IT_MATTERS:') and current_gap:
                current_gap['why_it_matters'] = line.replace('WHY_IT_MATTERS:', '').strip()
            elif line.startswith('RESEARCH_QUESTION:') and current_gap:
                current_gap['proposed_research_question'] = line.replace('RESEARCH_QUESTION:', '').strip()
            elif line.startswith('HYPOTHESIS:') and current_gap:
                current_gap['proposed_hypothesis'] = line.replace('HYPOTHESIS:', '').strip()
            elif line.startswith('METHODOLOGY:') and current_gap:
                current_gap['experimental_methodology'] = line.replace('METHODOLOGY:', '').strip()
            elif line.startswith('FEASIBILITY:') and current_gap:
                current_gap['feasibility'] = line.replace('FEASIBILITY:', '').strip()
            elif line.startswith('UNCERTAINTIES:') and current_gap:
                current_gap['remaining_uncertainties'] = line.replace('UNCERTAINTIES:', '').strip()
            elif line.startswith('REASONING:') and current_gap:
                current_gap['reasoning'] = line.replace('REASONING:', '').strip()
            elif line.startswith('CONFIDENCE:') and current_gap:
                current_gap['confidence'] = line.replace('CONFIDENCE:', '').strip().lower()
            elif line.startswith('DIRECTION:') and current_gap:
                current_gap['potential_direction'] = line.replace('DIRECTION:', '').strip()

        if current_gap:
            gaps.append(current_gap)

        return gaps

    def _find_evidence(self, gap: Dict[str, Any], papers_analysis: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Find supporting evidence for a gap."""
        evidence = []
        gap_terms = [w for w in re.findall(r"[a-z0-9]{4,}", gap.get("description", "").lower())][:6]
        for analysis in papers_analysis:
            for limitation in analysis.get('explicit_limitations', []):
                txt = limitation.get('text', '') if isinstance(limitation, dict) else str(limitation)
                if any(word in txt.lower() for word in gap_terms):
                    evidence.append({
                        "paper_id": analysis.get('paper_id', 'unknown'),
                        "type": "explicit",
                        "text": txt,
                    })

            for limitation in analysis.get('inferred_limitations', []):
                txt = limitation.get('text', '') if isinstance(limitation, dict) else str(limitation)
                if any(word in txt.lower() for word in gap_terms):
                    evidence.append({
                        "paper_id": analysis.get('paper_id', 'unknown'),
                        "type": "inferred",
                        "text": txt,
                    })

        return evidence[:3]

    def _assess_confidence(self, gap: Dict[str, Any], papers_analysis: List[Dict[str, Any]]) -> str:
        """Assess confidence level for a gap."""
        if 'confidence' in gap and gap['confidence']:
            return gap['confidence']

        evidence = self._find_evidence(gap, papers_analysis)
        if len(evidence) >= 3:
            return "high"
        elif len(evidence) >= 1:
            return "medium"
        else:
            return "low"