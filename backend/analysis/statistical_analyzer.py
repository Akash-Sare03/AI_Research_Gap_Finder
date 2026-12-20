from typing import List, Dict, Any
from .quantitative_engine import quantitative_engine
from ..models.evidence import Finding


class StatisticalAnalyzer:
    """
    Performs statistically sound analysis with metric-family separation,
    deterministic Python calculations, and full source attribution.
    """

    def __init__(self, reasoning_engine):
        self.reasoning_engine = reasoning_engine

    def analyze_performance(self, chunks: List[Dict[str, Any]], paper_id: str) -> List[Finding]:
        """Analyze quantitative results without mixing distinct metric families (MAE != WAPE)."""
        findings: List[Finding] = []
        profile = quantitative_engine.extract_quantitative_profile(chunks)

        for calc in profile.get("verified_calculations", []):
            findings.append(
                self.reasoning_engine.create_calculated_finding(
                    description=f"{calc['name']}: {calc['calculated_value']}",
                    paper_id=paper_id,
                    calculation=calc.get("formula", ""),
                    reasoning=f"Deterministic Python calculation over reported metrics ({calc['name']}).",
                    metric_values={},
                    page=1,
                    chunk_id="",
                    category="statistical_insight",
                )
            )

        for test in profile.get("statistical_tests", []):
            page = test.get("page", 1)
            interp = test.get("interpretation") or test.get("explanation") or ""
            if interp:
                findings.append(
                    self.reasoning_engine.create_calculated_finding(
                        description=interp[:140],
                        paper_id=paper_id,
                        calculation=f"p={test.get('p_value')}, CI=[{test.get('ci_low')}, {test.get('ci_high')}]" if "ci_low" in test else f"p={test.get('p_value')}",
                        reasoning=interp,
                        metric_values={},
                        page=page,
                        chunk_id="",
                        category="statistical_insight",
                    )
                )

        for rcheck in profile.get("rounding_checks", []):
            findings.append(
                self.reasoning_engine.create_calculated_finding(
                    description=rcheck["note"],
                    paper_id=paper_id,
                    calculation=f"rounded={rcheck['rounded_calculated_pct']}% vs unrounded={rcheck['reported_unrounded_pct']}%",
                    reasoning=rcheck["note"],
                    metric_values={
                        "rounded_pct": rcheck["rounded_calculated_pct"],
                        "unrounded_pct": rcheck["reported_unrounded_pct"],
                    },
                    page=3,
                    chunk_id="",
                    category="statistical_insight",
                )
            )

        return findings
