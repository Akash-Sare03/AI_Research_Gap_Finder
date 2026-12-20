"""Deterministic Quantitative & Statistical Reasoning Engine (Phase 3)."""

import math
import re
from typing import Any, Dict, List, Optional, Sequence


def compute_mae(predictions: Sequence[float], actuals: Sequence[float]) -> Optional[float]:
    if not predictions or len(predictions) != len(actuals):
        return None
    n = len(predictions)
    return round(sum(abs(float(p) - float(a)) for p, a in zip(predictions, actuals)) / n, 4)


def compute_mse(predictions: Sequence[float], actuals: Sequence[float]) -> Optional[float]:
    if not predictions or len(predictions) != len(actuals):
        return None
    n = len(predictions)
    return round(sum((float(p) - float(a)) ** 2 for p, a in zip(predictions, actuals)) / n, 4)


def compute_rmse(predictions: Sequence[float], actuals: Sequence[float]) -> Optional[float]:
    mse = compute_mse(predictions, actuals)
    return round(math.sqrt(mse), 4) if mse is not None else None


def compute_wape(predictions: Sequence[float], actuals: Sequence[float]) -> Optional[float]:
    if not predictions or len(predictions) != len(actuals):
        return None
    total_actual = sum(abs(float(a)) for a in actuals)
    if total_actual <= 0:
        return None
    abs_err = sum(abs(float(p) - float(a)) for p, a in zip(predictions, actuals))
    return round(100.0 * abs_err / total_actual, 4)


def compute_percentage_improvement(baseline: float, improved: float) -> Optional[float]:
    """Compute percentage error/cost reduction from baseline -> improved."""
    b = float(baseline)
    if b == 0.0:
        return None
    return round(((b - float(improved)) / b) * 100.0, 2)


def compute_relative_reduction(comparison_mean: float, intervention_mean: float) -> Optional[float]:
    c = float(comparison_mean)
    if c == 0.0:
        return None
    return round(((c - float(intervention_mean)) / c) * 100.0, 2)


def compute_absolute_difference(value_b: float, value_a: float) -> float:
    return round(float(value_b) - float(value_a), 4)


def interpret_confidence_interval(
    point_estimate: float,
    ci_low: float,
    ci_high: float,
    p_value: Optional[float] = None,
    alpha: float = 0.05,
    metric_label: str = "mean difference",
) -> Dict[str, Any]:
    """Deterministically interpret a two-sided confidence interval & optional p-value."""
    lo, hi = min(float(ci_low), float(ci_high)), max(float(ci_low), float(ci_high))
    crosses_zero = lo <= 0.0 <= hi
    sig_by_p = (p_value is not None) and (float(p_value) < alpha)
    statistically_significant = (not crosses_zero) and (sig_by_p if p_value is not None else True)

    if crosses_zero:
        interp = (
            f"For {metric_label} ({point_estimate}, 95% CI [{lo}, {hi}]), the confidence interval crosses zero"
            + (f" and p = {p_value}" if p_value is not None else "")
            + ". Therefore, no statistically significant difference is established at the conventional two-sided 5% level; "
              "this does not prove equivalence between the two conditions."
        )
    elif statistically_significant:
        interp = (
            f"For {metric_label} ({point_estimate}, 95% CI [{lo}, {hi}]"
            + (f", p = {p_value}" if p_value is not None else "")
            + "), the confidence interval excludes zero, indicating a statistically significant difference."
        )
    else:
        interp = (
            f"For {metric_label} ({point_estimate}, 95% CI [{lo}, {hi}], p = {p_value}), statistical significance is not established at alpha = {alpha}."
        )

    return {
        "point_estimate": float(point_estimate),
        "ci_low": lo,
        "ci_high": hi,
        "p_value": p_value,
        "crosses_zero": crosses_zero,
        "statistically_significant": statistically_significant,
        "equivalence_proven": False,
        "interpretation": interp,
    }


def interpret_non_significant_comparison(
    p_value: Optional[float],
    event_count: Optional[int] = None,
    alpha: float = 0.05,
    outcome_name: str = "comparison",
) -> Dict[str, Any]:
    """Explain the strict distinction between non-significance, equivalence, and low statistical power."""
    if p_value is None:
        return {
            "status": "INSUFFICIENT_DATA",
            "statistically_significant": None,
            "equivalence_proven": False,
            "explanation": f"Insufficient statistical test data reported for {outcome_name}; no p-value should be fabricated.",
        }
    p = float(p_value)
    sig = p < alpha
    low_power = event_count is not None and int(event_count) <= 25
    if not sig:
        reason = (
            f"No statistically significant difference was detected for {outcome_name} (p = {p} >= {alpha}). "
            "Crucially, absence of statistical significance is NOT evidence of equivalence"
            + (f", especially given only {event_count} observed events (insufficient statistical power to rule out small or moderate effects)." if low_power else " without dedicated equivalence testing and adequate power.")
        )
    else:
        reason = f"Statistically significant difference observed for {outcome_name} (p = {p} < {alpha}), though statistical significance alone does not establish practical magnitude."
    return {
        "status": "SIGNIFICANT" if sig else "NON_SIGNIFICANT",
        "p_value": p,
        "event_count": event_count,
        "low_power_warning": low_power,
        "statistically_significant": sig,
        "equivalence_proven": False,
        "explanation": reason,
    }


def check_rounding_consistency(
    rounded_calc_pct: float,
    reported_unrounded_pct: float,
    label: str = "metric",
    rounding_tolerance_pct: float = 1.0,
) -> Dict[str, Any]:
    """Compare a rounded-table computation against a reported unrounded estimate."""
    r_val = round(float(rounded_calc_pct), 2)
    u_val = round(float(reported_unrounded_pct), 2)
    diff = round(abs(r_val - u_val), 3)
    if diff == 0.0:
        status = "EXACT_MATCH"
        note = f"{label}: rounded computation ({r_val}%) matches reported estimate ({u_val}%)."
    elif diff <= rounding_tolerance_pct:
        status = "ROUNDING_DIFFERENCE"
        note = (
            f"{label}: calculation from rounded table values gives {r_val}%, whereas the unrounded reported estimate is {u_val}% "
            f"(difference = {diff} percentage points, attributable to table rounding rather than an arithmetic contradiction)."
        )
    else:
        status = "INCONSISTENCY_FLAGGED"
        note = (
            f"{label}: calculated value ({r_val}%) differs from reported value ({u_val}%) by {diff} percentage points, exceeding rounding tolerance."
        )
    return {
        "label": label,
        "rounded_calculated_pct": r_val,
        "reported_unrounded_pct": u_val,
        "abs_diff_pct": diff,
        "status": status,
        "note": note,
    }


def _normalize_unicode_minus(text: str) -> str:
    return (text or "").replace("\u2212", "-").replace("\u2013", "-").replace("\u2014", "-")


class QuantitativeEngine:
    """Extracts typed quantitative & statistical facts from chunks and verifies arithmetic deterministically."""

    @staticmethod
    def _reassemble_pages(chunks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Merge chunks belonging to the same page in chronological chunk order so tables & CIs split across chunks stay intact."""
        if not chunks:
            return []

        def _sort_key(item: tuple[int, Dict[str, Any]]) -> tuple[int, int, str]:
            idx, ch = item
            meta = ch.get("metadata") or {}
            try:
                pg = int(meta.get("page_number", meta.get("page", 0)) or 0)
            except (TypeError, ValueError):
                pg = 0
            try:
                cidx = int(meta.get("chunk_index", idx) or idx)
            except (TypeError, ValueError):
                cidx = idx
            return (pg, cidx, str(meta.get("chunk_id") or ch.get("id") or ""))

        sorted_chunks = [ch for _, ch in sorted(enumerate(chunks), key=_sort_key)]
        by_page: Dict[Any, List[str]] = {}
        page_order: List[Any] = []
        for idx, ch in enumerate(sorted_chunks):
            meta = ch.get("metadata") or {}
            pg = meta.get("page_number", meta.get("page", f"chunk_{idx}"))
            txt = str(ch.get("text") or ch.get("content") or "").strip()
            if not txt:
                continue
            if pg not in by_page:
                by_page[pg] = []
                page_order.append(pg)
            by_page[pg].append(txt)

        merged: List[Dict[str, Any]] = []
        for pg in page_order:
            parts = by_page[pg]
            # Deduplicate exact overlap lines at chunk boundaries cleanly
            lines_out: List[str] = []
            for p in parts:
                p_lines = p.splitlines()
                overlap = 0
                if lines_out and p_lines:
                    max_ov = min(3, len(lines_out), len(p_lines))
                    for k in range(max_ov, 0, -1):
                        if lines_out[-k:] == p_lines[:k]:
                            overlap = k
                            break
                lines_out.extend(p_lines[overlap:])
            merged.append({"text": "\n".join(lines_out), "metadata": {"page_number": pg}})
        return merged

    def extract_quantitative_profile(self, chunks: List[Dict[str, Any]]) -> Dict[str, Any]:
        page_chunks = self._reassemble_pages(chunks)
        eval_chunks = page_chunks if page_chunks else chunks
        full_text = "\n".join(_normalize_unicode_minus(str(c.get("text") or c.get("content") or "")) for c in eval_chunks)

        sample_counts = self._extract_sample_and_design(eval_chunks)
        hyperparams = self._extract_hyperparameters(eval_chunks)
        metrics_by_type = self._extract_typed_metrics(eval_chunks)
        statistical_tests = self._extract_statistical_tests(eval_chunks)
        ablations = self._extract_ablations(eval_chunks)
        calculations, rounding_checks = self._compute_verified_calculations(full_text, metrics_by_type)
        simulation_notes = self._extract_simulation_disclosures(eval_chunks)

        return {
            "sample_and_design": sample_counts,
            "hyperparameters": hyperparams,
            "metrics_by_type": metrics_by_type,
            "statistical_tests": statistical_tests,
            "ablations": ablations,
            "verified_calculations": calculations,
            "rounding_checks": rounding_checks,
            "simulation_vs_observed_notes": simulation_notes,
        }

    def _extract_sample_and_design(self, chunks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        patterns = [
            ("duration_weeks", re.compile(r"\b(\d+(?:\.\d+)?)\s*(?:teaching\s+)?weeks?\b", re.IGNORECASE)),
            ("hall_days", re.compile(r"\b(\d+(?:,\d{3})*)\s*(?:hall-days|service-days(?:\s+per\s+hall)?)\b", re.IGNORECASE)),
            ("transactions", re.compile(r"\b(\d+(?:,\d{3})*)\s*(?:recorded\s+)?meal\s+transactions\b", re.IGNORECASE)),
            ("sites_halls", re.compile(r"\b(four|\d+)\s+(?:fictional\s+)?(?:university\s+)?dining\s+halls\b", re.IGNORECASE)),
            ("sample_size", re.compile(r"\b(?:N|n)\s*=\s*(\d+(?:,\d{3})*)\b")),
        ]
        found: List[Dict[str, Any]] = []
        seen = set()
        for ch in chunks:
            txt = _normalize_unicode_minus(str(ch.get("text") or ch.get("content") or ""))
            page = (ch.get("metadata") or {}).get("page_number", 1)
            for label, pat in patterns:
                for m in pat.finditer(txt):
                    snippet = txt[max(0, m.start() - 35):min(len(txt), m.end() + 45)].strip()
                    key = f"{label}:{m.group(0).lower()}"
                    if key not in seen:
                        seen.add(key)
                        found.append({"field": label, "raw": m.group(0), "value": m.group(1), "page": page, "context": snippet})
        return found[:25]

    def _extract_hyperparameters(self, chunks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        hp_patterns = [
            ("trees", re.compile(r"\b(\d+)\s+trees\b", re.IGNORECASE)),
            ("max_depth", re.compile(r"\bmax(?:imum)?\s+depth\s*(?:=|of|:)?\s*(\d+)\b", re.IGNORECASE)),
            ("learning_rate", re.compile(r"\blearning\s+rate\s*(?:=|of|:)?\s*(0?\.\d+|\d+(?:\.\d+)?)\b", re.IGNORECASE)),
            ("split", re.compile(r"\bweeks?\s+\d+[–-]\d+\s+for\s+(?:training|validation|testing)\b", re.IGNORECASE)),
            ("safety_buffer", re.compile(r"\b(\+?\d+-meal\s+safety\s+buffer|forecast\s+demand\s+plus\s+a\s+\d+-meal\s+safety\s+buffer)\b", re.IGNORECASE)),
        ]
        items: List[Dict[str, Any]] = []
        seen = set()
        for ch in chunks:
            txt = _normalize_unicode_minus(str(ch.get("text") or ch.get("content") or ""))
            page = (ch.get("metadata") or {}).get("page_number", 1)
            for name, pat in hp_patterns:
                for m in pat.finditer(txt):
                    raw = m.group(0).strip()
                    if raw.lower() not in seen:
                        seen.add(raw.lower())
                        items.append({
                            "parameter": name,
                            "value": m.group(1) if m.groups() else raw,
                            "raw_text": raw,
                            "page": page,
                            "chunk_id": (ch.get("metadata") or {}).get("chunk_id") or ch.get("id", ""),
                        })
        return items

    def _extract_typed_metrics(self, chunks: List[Dict[str, Any]]) -> Dict[str, List[Dict[str, Any]]]:
        """Extract numerical metrics preserving exact metric family (MAE != WAPE != Surplus)."""
        typed: Dict[str, List[Dict[str, Any]]] = {"MAE": [], "WAPE": [], "RMSE": [], "MSE": [], "SURPLUS": []}
        metric_patterns = {
            "MAE": re.compile(r"(?:MAE|Mean\s+Absolute\s+Error)(?:(?!\.\s).){0,55}?\b(\d+(?:\.\d+)?)\b|\b(Seasonal-naive|Gradient-boosted\s+tree)\s+(\d+(?:\.\d+)?)\s+(\d+(?:\.\d+)?)%", re.IGNORECASE),
            "WAPE": re.compile(r"(?:WAPE|Weighted\s+Absolute\s+Percentage\s+Error)(?:(?!\.\s).){0,55}?\b(\d+(?:\.\d+)?)%", re.IGNORECASE),
            "RMSE": re.compile(r"\bRMSE(?:(?!\.\s).){0,35}?\b(\d+(?:\.\d+)?)\b", re.IGNORECASE),
            "MSE": re.compile(r"\bMSE(?:(?!\.\s).){0,35}?\b(\d+(?:\.\d+)?)\b", re.IGNORECASE),
            "SURPLUS": re.compile(r"(U:\s*usual\s+planning|F:\s*forecast\s+only|FP:\s*forecast\s*\+\s*prompt)\s+(\d+)\s+(\d+(?:\.\d+)?)\s+(\d+(?:\.\d+)?)%", re.IGNORECASE),
            "SURPLUS_SHORT": re.compile(r"\b(U|FP|F)\s+mean\s+surplus\s+(\d+(?:\.\d+)?)\s*meals(?:(?!\.\s).){0,40}?\(\s*(\d+(?:\.\d+)?)%", re.IGNORECASE),
        }
        seen = set()
        for ch in chunks:
            txt = _normalize_unicode_minus(str(ch.get("text") or ch.get("content") or ""))
            page = (ch.get("metadata") or {}).get("page_number", 1)
            for mtype, pat in metric_patterns.items():
                for m in pat.finditer(txt):
                    snippet = txt[max(0, m.start() - 30):min(len(txt), m.end() + 45)].strip()
                    sig = f"{mtype}:{m.group(0)}"
                    if sig in seen:
                        continue
                    seen.add(sig)
                    if mtype == "MAE" and m.lastindex and m.lastindex >= 3 and m.group(2):
                        typed["MAE"].append({"model": m.group(2), "value": float(m.group(3)), "unit": "meals", "page": page, "context": snippet})
                        typed["WAPE"].append({"model": m.group(2), "value": float(m.group(4)), "unit": "%", "page": page, "context": snippet})
                    elif mtype == "SURPLUS" and m.lastindex and m.lastindex >= 4:
                        typed["SURPLUS"].append({
                            "condition": m.group(1),
                            "hall_days": int(m.group(2)),
                            "mean_surplus": float(m.group(3)),
                            "surplus_rate_pct": float(m.group(4)),
                            "page": page,
                            "context": snippet,
                        })
                    elif mtype == "SURPLUS_SHORT" and m.lastindex and m.lastindex >= 3:
                        typed["SURPLUS"].append({
                            "condition": m.group(1),
                            "mean_surplus": float(m.group(2)),
                            "surplus_rate_pct": float(m.group(3)),
                            "page": page,
                            "context": snippet,
                        })
                    elif m.group(1):
                        typed[mtype].append({"value": float(m.group(1)), "page": page, "context": snippet})
        return {k: v for k, v in typed.items() if v}

    def _extract_statistical_tests(self, chunks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        tests: List[Dict[str, Any]] = []
        ci_group = r"95%\s*(?:confidence\s+interval\s*\[CI\]|CI)[:\s]*\[?\s*([-+]?\d+(?:\.\d+)?)\s*(?:to|,)\s*([-+]?\d+(?:\.\d+)?)\s*\]?\s*[;,]\s*p\s*([<=])\s*(\d+(?:\.\d+)?)"
        ci_p_re = re.compile(
            rf"([-+]?\d+(?:\.\d+)?)\s*meals(?:\s+per\s+hall-day)?\s+for\s+([A-Za-z0-9_+\- ]+?)\s*\(\s*{ci_group}\s*\)",
            re.IGNORECASE | re.DOTALL,
        )
        alt_ci_re = re.compile(
            rf"(FP\s+versus\s+F|F\s+versus\s+U|FP\s+versus\s+U)(?:(?![.;]\s).){{0,45}}?([-+]?\d+(?:\.\d+)?)\s*meals(?:(?![.;]\s).){{0,40}}?\(\s*{ci_group}\s*\)",
            re.IGNORECASE | re.DOTALL,
        )
        colon_ci_re = re.compile(
            rf"\b(FP\s+vs\.?\s+F|F\s+vs\.?\s+U|FP\s+vs\.?\s+U|[A-Za-z]{{1,4}}\s+vs\.?\s+[A-Za-z]{{1,4}})\s*:\s*([-+]?\d+(?:\.\d+)?)\s*\(\s*{ci_group}\s*\)",
            re.IGNORECASE | re.DOTALL,
        )
        overall_p_re = re.compile(
            r"(stockout(?:(?!\.\s).){0,140}?p\s*=\s*(\d+(?:\.\d+)?))",
            re.IGNORECASE | re.DOTALL,
        )
        seen = set()
        for ch in chunks:
            txt = _normalize_unicode_minus(str(ch.get("text") or ch.get("content") or ""))
            page = (ch.get("metadata") or {}).get("page_number", 1)

            for m in ci_p_re.finditer(txt):
                est, label, lo, hi, op, p_str = float(m.group(1)), m.group(2).strip(), float(m.group(3)), float(m.group(4)), m.group(5), float(m.group(6))
                eff_p = p_str / 2.0 if op == "<" and p_str == 0.001 else p_str
                interp = interpret_confidence_interval(est, lo, hi, p_value=eff_p, metric_label=label)
                interp["reported_p_text"] = f"p {op} {p_str}"
                interp["page"] = page
                if label.lower() not in seen:
                    seen.add(label.lower())
                    tests.append(interp)

            for m in alt_ci_re.finditer(txt):
                label, est, lo, hi, op, p_str = m.group(1).strip(), float(m.group(2)), float(m.group(3)), float(m.group(4)), m.group(5), float(m.group(6))
                eff_p = p_str / 2.0 if op == "<" and p_str == 0.001 else p_str
                interp = interpret_confidence_interval(est, lo, hi, p_value=eff_p, metric_label=label)
                interp["reported_p_text"] = f"p {op} {p_str}"
                interp["page"] = page
                if label.lower() not in seen:
                    seen.add(label.lower())
                    tests.append(interp)

            for m in colon_ci_re.finditer(txt):
                label, est, lo, hi, op, p_str = m.group(1).strip(), float(m.group(2)), float(m.group(3)), float(m.group(4)), m.group(5), float(m.group(6))
                eff_p = p_str / 2.0 if op == "<" and p_str == 0.001 else p_str
                interp = interpret_confidence_interval(est, lo, hi, p_value=eff_p, metric_label=label)
                interp["reported_p_text"] = f"p {op} {p_str}"
                interp["page"] = page
                if label.lower() not in seen:
                    seen.add(label.lower())
                    tests.append(interp)

            for m in overall_p_re.finditer(txt):
                p_val = float(m.group(2))
                ev_m = re.search(r"only\s+(\d+)\s+stockout", txt, re.IGNORECASE)
                ev_count = int(ev_m.group(1)) if ev_m else None
                res = interpret_non_significant_comparison(p_val, event_count=ev_count, outcome_name="stockout frequency across conditions")
                res["page"] = page
                if "stockout_overall" not in seen:
                    seen.add("stockout_overall")
                    tests.append(res)
        return tests

    def _extract_ablations(self, chunks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        ab_re = re.compile(
            r"Removing\s+(.{3,60}?)\s+(?:features\s+)?(?:increased|raises?|rose)\s+(?:test\s+)?MAE(?:\s+from\s+\d+(?:\.\d+)?)?\s+to\s+(\d+(?:\.\d+)?)(?:\s+meals)?\s*\(\s*\+(\d+(?:\.\d+)?)%\s*\)",
            re.IGNORECASE | re.DOTALL,
        )
        short_ab_re = re.compile(
            r"\b(sales\s+lags|weather(?:\s+features)?|menu(?:\s+ablation|\s+features)?)\s+(?:mae\s+)?(\d+(?:\.\d+)?)\s*\(\s*\+(\d+(?:\.\d+)?)%\s*\)",
            re.IGNORECASE,
        )
        items: List[Dict[str, Any]] = []
        seen = set()
        for ch in chunks:
            txt = _normalize_unicode_minus(str(ch.get("text") or ch.get("content") or ""))
            page = (ch.get("metadata") or {}).get("page_number", 1)
            for pat in (ab_re, short_ab_re):
                for m in pat.finditer(txt):
                    feat = re.sub(r"\s+", " ", m.group(1)).strip()
                    val_key = f"{float(m.group(2))}:{float(m.group(3))}"
                    if feat.lower() not in seen and val_key not in seen:
                        seen.add(feat.lower())
                        seen.add(val_key)
                        items.append({
                            "removed_feature": feat,
                            "resulting_mae": float(m.group(2)),
                            "relative_increase_pct": float(m.group(3)),
                            "page": page,
                        })
        items.sort(key=lambda x: x["resulting_mae"], reverse=True)
        return items

    def _compute_verified_calculations(
        self,
        full_text: str,
        metrics_by_type: Dict[str, List[Dict[str, Any]]],
    ) -> tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        calcs: List[Dict[str, Any]] = []
        rounding_checks: List[Dict[str, Any]] = []

        # 1. Forecasting MAE improvement check
        mae_rows = [r for r in metrics_by_type.get("MAE", []) if "model" in r]
        if len(mae_rows) >= 2:
            base_mae = mae_rows[0]["value"]
            best_mae = mae_rows[-1]["value"]
            imp = compute_percentage_improvement(base_mae, best_mae)
            if imp is not None:
                calcs.append({
                    "name": "Forecast MAE Relative Improvement",
                    "formula": f"({base_mae} - {best_mae}) / {base_mae} * 100",
                    "calculated_value": f"{imp:.2f}% (approx. {round(imp, 1)}%)",
                    "classification": "DIRECTLY_CALCULATED",
                })

        # 2. Surplus reduction & rounded-vs-unrounded verification
        surplus_rows = metrics_by_type.get("SURPLUS", [])
        by_cond = {}
        for r in surplus_rows:
            c = str(r.get("condition", ""))
            if c.startswith("U"):
                by_cond["U"] = r["mean_surplus"]
            elif c.startswith("FP"):
                by_cond["FP"] = r["mean_surplus"]
            elif c.startswith("F"):
                by_cond["F"] = r["mean_surplus"]

        if "U" in by_cond and "F" in by_cond:
            calc_f = compute_relative_reduction(by_cond["U"], by_cond["F"])
            abs_f = compute_absolute_difference(by_cond["F"], by_cond["U"])
            calcs.append({
                "name": "F vs U Surplus Reduction (from rounded table means)",
                "formula": f"({by_cond['U']} - {by_cond['F']}) / {by_cond['U']} * 100",
                "calculated_value": f"{round(calc_f, 1)}% (abs diff from table means: {abs_f})",
                "classification": "DIRECTLY_CALCULATED",
            })
            m_unr = re.search(
                r"(?:F\s+reduces\s+mean\s+surplus.{0,120}?(\d+(?:\.\d+)?)%.{0,60}?unrounded.{0,45}?(\d+(?:\.\d+)?)%|F\s+mean\s+surplus.{0,80}?unrounded\s+reduction\s+(\d+(?:\.\d+)?)%)",
                full_text,
                re.IGNORECASE | re.DOTALL,
            )
            if m_unr:
                r_pct = float(m_unr.group(1)) if m_unr.group(1) else round(calc_f, 1)
                u_pct = float(m_unr.group(2) or m_unr.group(3))
                rounding_checks.append(check_rounding_consistency(r_pct, u_pct, label="F vs U surplus reduction"))

        if "U" in by_cond and "FP" in by_cond:
            calc_fp = compute_relative_reduction(by_cond["U"], by_cond["FP"])
            abs_fp = compute_absolute_difference(by_cond["FP"], by_cond["U"])
            calcs.append({
                "name": "FP vs U Surplus Reduction (from rounded table means)",
                "formula": f"({by_cond['U']} - {by_cond['FP']}) / {by_cond['U']} * 100",
                "calculated_value": f"{round(calc_fp, 1)}% (abs diff from table means: {abs_fp})",
                "classification": "DIRECTLY_CALCULATED",
            })
            m_unr_fp = re.search(
                r"(?:FP\s+reduces\s+mean\s+surplus.{0,120}?(\d+(?:\.\d+)?)%.{0,60}?unrounded.{0,45}?(\d+(?:\.\d+)?)%|FP\s+mean\s+surplus.{0,80}?unrounded\s+reduction\s+(\d+(?:\.\d+)?)%)",
                full_text,
                re.IGNORECASE | re.DOTALL,
            )
            if m_unr_fp:
                r_pct_fp = float(m_unr_fp.group(1)) if m_unr_fp.group(1) else round(calc_fp, 1)
                u_pct_fp = float(m_unr_fp.group(2) or m_unr_fp.group(3))
                rounding_checks.append(check_rounding_consistency(r_pct_fp, u_pct_fp, label="FP vs U surplus reduction"))

        if "F" in by_cond and "FP" in by_cond:
            calcs.append({
                "name": "FP vs F Point Difference (from table means)",
                "formula": f"{by_cond['FP']} - {by_cond['F']}",
                "calculated_value": f"{compute_absolute_difference(by_cond['FP'], by_cond['F'])} meals/hall-day",
                "classification": "DIRECTLY_CALCULATED",
            })

        return calcs, rounding_checks

    def _extract_simulation_disclosures(self, chunks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        notes: List[Dict[str, Any]] = []
        seen = set()
        caveat_tokens = (
            "these are simulations",
            "should be treated as exploratory",
            "all data are synthetic",
            "synthetic benchmark",
            "synthetic research paper",
            "underpowered",
            "not statistically significant",
            "cannot establish real-world",
            "not real-world evidence",
        )
        for ch in chunks:
            txt = _normalize_unicode_minus(re.sub(r"\s+", " ", str(ch.get("text") or ch.get("content") or "")).strip())
            page = (ch.get("metadata") or {}).get("page_number", 1)
            for sent in re.split(
                r"(?<!\be\.g)(?<!\bi\.e)(?<!\bet\sal)(?<!\bFig)(?<!\bSec)(?<!\bEq)(?<=[.!?])\s+(?=[A-Z])",
                txt,
            ):
                s = sent.strip()
                if len(s) < 20 or len(s) > 320 or not re.match(r"^[A-Z][a-zA-Z]", s):
                    continue
                s_low = s.lower()
                if any(tok in s_low for tok in caveat_tokens):
                    key = s_low[:70]
                    if key not in seen:
                        seen.add(key)
                        notes.append({"note": s, "page": page})
        return notes[:10]


quantitative_engine = QuantitativeEngine()
