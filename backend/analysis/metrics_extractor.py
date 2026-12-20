# backend/analysis/metrics_extractor.py

import re
from typing import Dict, Any, List, Optional
from .quantitative_engine import quantitative_engine


class MetricsExtractor:
    """Extract typed performance metrics, hyperparameters, and verified calculations from papers."""

    def extract_metrics(self, text: str, chunks: Optional[List[Dict[str, Any]]] = None) -> Dict[str, Any]:
        """Extract domain-agnostic quantitative metrics, hyperparameters, and statistical checks."""
        metrics: Dict[str, Any] = {
            "percentages": [],
            "numbers": [],
            "benchmarks": [],
            "models": [],
        }

        percentage_pattern = r"(\d+\.?\d*)\s*%"
        for p in re.findall(percentage_pattern, text or ""):
            try:
                metrics["percentages"].append(float(p))
            except ValueError:
                pass

        # Extract named models cleanly (scientific & ML models, avoiding generic false positives)
        model_patterns = [
            r"\b(Seasonal-naive|Gradient-boosted\s+tree|Random\s+Forest|XGBoost|LightGBM|Linear\s+Regression|Logistic\s+Regression|ARIMA)\b",
            r"\b(Claude|GPT-\d+\w*|Gemini|LLaMA[-\d]*|DeepSeek[-\w]*|Qwen[-\w]*)\b",
            r"\b([A-Z][a-z]+(?:[-_ ][A-Za-z]+){0,2})\s+(?:model|baseline|regressor|classifier)\b",
        ]
        generic_stop = {"improving", "existing", "new", "theoretical", "the", "for", "with", "this", "each", "forecast", "best"}
        seen_models = set()
        for pattern in model_patterns:
            for match in re.findall(pattern, text or "", re.IGNORECASE):
                clean = str(match).strip()
                if len(clean) > 2 and clean.lower() not in generic_stop and clean.lower() not in seen_models:
                    seen_models.add(clean.lower())
                    metrics["models"].append(clean)

        benchmark_names = [
            "GPQA", "MMLU", "HumanEval", "MBPP", "HLE", "CritPt",
            "BrowseComp", "DeepSWE", "ProgramBench", "FrontierSWE",
            "SWE-Marathon", "Terminal-Bench", "PostTrainBench",
            "MLS-Bench", "SciCode", "DeepSearchQA", "ResearchRubrics",
        ]
        for bench in benchmark_names:
            if re.search(rf"\b{re.escape(bench)}\b", text or ""):
                metrics["benchmarks"].append(bench)

        if metrics["percentages"]:
            metrics["stats"] = {
                "count": len(metrics["percentages"]),
                "average": round(sum(metrics["percentages"]) / len(metrics["percentages"]), 2),
                "max": max(metrics["percentages"]),
                "min": min(metrics["percentages"]),
            }

        source_chunks = chunks if chunks is not None else [{"text": text or "", "metadata": {"page_number": 1}}]
        quant = quantitative_engine.extract_quantitative_profile(source_chunks)
        metrics["quantitative_profile"] = quant
        metrics["hyperparameters"] = quant.get("hyperparameters", [])
        metrics["metrics_by_type"] = quant.get("metrics_by_type", {})
        metrics["statistical_tests"] = quant.get("statistical_tests", [])
        metrics["ablations"] = quant.get("ablations", [])
        metrics["verified_calculations"] = quant.get("verified_calculations", [])
        metrics["rounding_checks"] = quant.get("rounding_checks", [])
        return metrics

    def format_for_display(self, metrics: Dict[str, Any]) -> str:
        """Format metrics cleanly without confusing heterogeneous units."""
        output = ["## Performance & Quantitative Metrics\n"]
        by_type = metrics.get("metrics_by_type", {})
        for mtype, rows in by_type.items():
            output.append(f"- **{mtype}**: {len(rows)} verified entries")
        if metrics.get("models"):
            output.append(f"**Models Identified:** {', '.join(metrics['models'][:8])}")
        if metrics.get("benchmarks"):
            output.append(f"**External Benchmarks Mentioned:** {', '.join(metrics['benchmarks'][:8])}")
        return "\n".join(output)
