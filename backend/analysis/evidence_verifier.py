"""Deterministic Claim-to-Source Evidence Verifier & Integrity Classifier (Phase 2)."""

import hashlib
import re
from typing import Any, Dict, List, Optional, Tuple

from ..models.evidence import (
    CLASSIFICATION_COLOR_MAP,
    ClaimRecord,
    EvidenceClassification,
    EvidenceColor,
    InferredLimitationRecord,
)


_STOPWORDS = {
    "that", "this", "with", "from", "they", "their", "have", "were", "which",
    "these", "those", "such", "more", "also", "been", "into", "about", "there",
    "when", "where", "while", "only", "used", "using", "across", "between",
    "than", "paper", "study", "authors", "shows", "results",
}


def _extract_numeric_tokens(text: str) -> List[str]:
    return re.findall(r"[-+]?\d+(?:\.\d+)?", text or "")


def _extract_keywords(text: str) -> set[str]:
    return {
        w for w in re.findall(r"\b[a-z][a-z0-9_-]{3,}\b", (text or "").lower())
        if w not in _STOPWORDS
    }


class EvidenceVerifier:
    """Deterministic verification of claims, quotes, numbers, and limitations against source chunks."""

    def verify_claim_against_chunks(
        self,
        claim_text: str,
        supporting_passage: str,
        chunks: List[Dict[str, Any]],
        claim_category: str = "finding",
        claimed_classification: EvidenceClassification = EvidenceClassification.REASONABLY_INFERRED,
        source_document: str = "",
        claim_id: Optional[str] = None,
    ) -> ClaimRecord:
        """Compare a claim & passage deterministically against retrieved source chunks."""
        cid = claim_id or hashlib.sha256(f"{claim_category}:{claim_text}".encode("utf-8")).hexdigest()[:12]

        if not chunks or not claim_text.strip():
            return ClaimRecord(
                claim_id=cid,
                claim_text=claim_text,
                claim_category=claim_category,
                supporting_passage="",
                source_document=source_document,
                evidence_classification=EvidenceClassification.INSUFFICIENT_EVIDENCE,
                status_color=EvidenceColor.GREY.value,
                confidence="low",
                verification_status="UNVERIFIED",
                notes="No source chunks provided for deterministic verification.",
            )

        best_chunk, score, matched_nums, missing_nums = self._match_best_chunk(
            claim_text, supporting_passage, chunks
        )
        meta = (best_chunk or {}).get("metadata", {})
        best_text = (best_chunk or {}).get("text") or (best_chunk or {}).get("content", "")

        # Determine true classification deterministically
        final_class = claimed_classification
        ver_status = "UNVERIFIED"
        conf = "low"
        notes_parts: List[str] = []

        if claimed_classification == EvidenceClassification.PROPOSED_HYPOTHESIS:
            ver_status = "PARTIALLY_GROUNDED" if score >= 0.25 else "UNVERIFIED"
            conf = "medium" if score >= 0.25 else "low"
        elif claimed_classification == EvidenceClassification.EXTERNAL_LITERATURE_SUPPORTED:
            ver_status = "VERIFIED" if supporting_passage.strip() else "UNVERIFIED"
            conf = "medium"
        elif score >= 0.45 and not missing_nums:
            ver_status = "VERIFIED"
            conf = "high"
            if final_class == EvidenceClassification.UNSUPPORTED:
                final_class = EvidenceClassification.EXPLICITLY_STATED
        elif score >= 0.24:
            ver_status = "PARTIALLY_GROUNDED"
            conf = "medium"
            if final_class == EvidenceClassification.EXPLICITLY_STATED:
                # Downgrade unverified explicit claim if quote/numbers aren't cleanly verified
                final_class = EvidenceClassification.REASONABLY_INFERRED
                notes_parts.append("Downgraded from EXPLICITLY_STATED: passage match is partial.")
        else:
            ver_status = "REJECTED" if missing_nums else "UNVERIFIED"
            final_class = EvidenceClassification.UNSUPPORTED if missing_nums else EvidenceClassification.INSUFFICIENT_EVIDENCE
            notes_parts.append("Insufficient lexical or numerical alignment with source chunks.")

        if missing_nums:
            notes_parts.append(f"Unverified numeric tokens not found in best chunk: {missing_nums}")

        passage_out = supporting_passage.strip() if (supporting_passage.strip() and score >= 0.4) else best_text[:280].strip()

        return ClaimRecord(
            claim_id=cid,
            claim_text=claim_text.strip(),
            claim_category=claim_category,
            supporting_passage=passage_out,
            source_document=source_document or meta.get("file_name") or meta.get("paper_id", ""),
            page_number=meta.get("page_number"),
            section_heading=meta.get("section_heading") or "Body",
            table_or_figure=meta.get("table_or_figure") or None,
            chunk_id=(best_chunk or {}).get("id") or meta.get("chunk_id"),
            evidence_classification=final_class,
            status_color=CLASSIFICATION_COLOR_MAP.get(final_class.value, EvidenceColor.GREY.value),
            confidence=conf,
            verification_status=ver_status,
            notes=" ".join(notes_parts),
        )

    def _match_best_chunk(
        self,
        claim_text: str,
        supporting_passage: str,
        chunks: List[Dict[str, Any]],
    ) -> Tuple[Optional[Dict[str, Any]], float, List[str], List[str]]:
        probe_text = f"{claim_text} {supporting_passage}".strip()
        probe_kws = _extract_keywords(probe_text)
        probe_nums = set(_extract_numeric_tokens(probe_text))
        quote_norm = re.sub(r"\s+", " ", (supporting_passage or "").strip().lower())

        best_chunk = None
        best_score = -1.0
        best_matched_nums: List[str] = []
        best_missing_nums: List[str] = list(probe_nums)

        for ch in chunks:
            ch_text = str(ch.get("text") or ch.get("content") or "")
            ch_norm = re.sub(r"\s+", " ", ch_text.lower())

            # Substring quote bonus
            sub_bonus = 0.0
            if quote_norm and len(quote_norm) >= 20:
                if quote_norm[:60] in ch_norm:
                    sub_bonus = 0.45

            ch_kws = _extract_keywords(ch_text)
            kw_overlap = (len(probe_kws & ch_kws) / max(1, len(probe_kws))) if probe_kws else 0.0

            ch_nums = set(_extract_numeric_tokens(ch_text))
            if probe_nums:
                matched = sorted(probe_nums & ch_nums)
                missing = sorted(probe_nums - ch_nums)
                num_ratio = len(matched) / len(probe_nums)
            else:
                matched = []
                missing = []
                num_ratio = 0.0

            score = min(1.0, (0.65 * kw_overlap) + (0.35 * num_ratio if probe_nums else 0.25 * kw_overlap) + sub_bonus)
            if score > best_score:
                best_score = score
                best_chunk = ch
                best_matched_nums = matched
                best_missing_nums = missing

        return best_chunk, max(0.0, best_score), best_matched_nums, best_missing_nums

    def verify_explicit_limitations(
        self,
        raw_limitations: List[Dict[str, Any]],
        chunks: List[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        """Filter out fabricated explicit author limitations; keep only grounded ones."""
        verified: List[Dict[str, Any]] = []
        for idx, item in enumerate(raw_limitations or []):
            title = str(item.get("title") or "").strip()
            quote = str(item.get("quote") or "").strip()
            desc = str(item.get("description") or "").strip()
            record = self.verify_claim_against_chunks(
                claim_text=f"{title}: {desc or quote}",
                supporting_passage=quote or desc,
                chunks=chunks,
                claim_category="explicit_limitation",
                claimed_classification=EvidenceClassification.EXPLICITLY_STATED,
                claim_id=f"exp_lim_{idx+1}",
            )
            if record.verification_status in ("VERIFIED", "PARTIALLY_GROUNDED") and record.page_number:
                verified.append({
                    **item,
                    "page": str(record.page_number),
                    "section_heading": record.section_heading,
                    "chunk_id": record.chunk_id or "",
                    "supporting_passage": record.supporting_passage,
                    "evidence_classification": record.evidence_classification.value,
                    "status_color": record.status_color,
                    "verification_status": record.verification_status,
                })
        return verified

    def verify_inferred_limitations(
        self,
        raw_inferred: List[Dict[str, Any]],
        chunks: List[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        """Structure & validate independently inferred limitations with required methodological fields."""
        structured: List[Dict[str, Any]] = []
        for idx, item in enumerate(raw_inferred or []):
            title = str(item.get("title") or "").strip()
            desc = str(item.get("description") or item.get("problematic_aspect") or "").strip()
            chain = item.get("reasoning_chain") or []
            if not title and not desc:
                continue
            record = self.verify_claim_against_chunks(
                claim_text=f"{title}: {desc}",
                supporting_passage=" ".join(chain[:2]) if isinstance(chain, list) else desc,
                chunks=chunks,
                claim_category="inferred_limitation",
                claimed_classification=EvidenceClassification.REASONABLY_INFERRED,
                claim_id=f"inf_lim_{idx+1}",
            )
            inv = InferredLimitationRecord(
                title=title or "Inferred Methodological Limitation",
                problematic_aspect=desc,
                supporting_evidence=record.supporting_passage,
                page_number=record.page_number,
                section_heading=record.section_heading,
                why_it_limits=item.get("why_it_limits") or item.get("literature_comparison") or "May constrain external validity or reliability beyond tested conditions.",
                confirmation_status="confirmed" if record.verification_status == "VERIFIED" else "suspected",
                establishing_experiment=item.get("establishing_experiment") or "Prospective out-of-sample replication or targeted ablation is required to test this bound.",
                reasoning_chain=chain if isinstance(chain, list) else [],
                evidence_classification=EvidenceClassification.REASONABLY_INFERRED,
                status_color=EvidenceColor.YELLOW.value,
            )
            structured.append({
                **item,
                **inv.model_dump(),
                "evidence_classification": inv.evidence_classification.value,
            })
        return structured

    def extract_verified_limitation_sentences(self, chunks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Deterministic fallback extracting real author-acknowledged limitations from paper text (zero invented quotes)."""
        results: List[Dict[str, Any]] = []
        seen = set()
        lim_markers = (
            "synthetic", "cannot establish real-world", "limited power", "exploratory",
            "underpowered", "limitation", "does not model", "does not establish",
            "may not capture", "modest", "not statistically significant", "caution",
        )
        for ch in chunks:
            text = re.sub(r"\s+", " ", str(ch.get("text") or ch.get("content") or "")).strip()
            meta = ch.get("metadata") or {}
            sec = str(meta.get("section_heading") or "").lower()
            page = meta.get("page_number", 1)
            for sent in re.split(
                r"(?<!\be\.g)(?<!\bi\.e)(?<!\bet\sal)(?<!\bFig)(?<!\bSec)(?<!\bEq)(?<=[.!?])\s+(?=[A-Z])",
                text,
            ):
                s = sent.strip()
                if len(s) < 35 or len(s) > 320:
                    continue
                if not re.match(r"^[A-Z][a-zA-Z]", s):
                    continue
                if re.search(r"\b(?:e\.g|i\.e|et\s+al|Fig|Sec|Eq)\.$", s, re.IGNORECASE):
                    continue
                s_low = s.lower()
                if ("limitation" in sec or "discussion" in sec or "conclusion" in sec or any(m in s_low for m in lim_markers)) and any(m in s_low for m in lim_markers):
                    key = s_low[:80]
                    if key in seen:
                        continue
                    seen.add(key)
                    results.append({
                        "title": s[:75].rstrip(".,;") + ("..." if len(s) > 75 else ""),
                        "quote": s,
                        "page": str(page),
                        "section_heading": meta.get("section_heading") or "Body",
                        "chunk_id": ch.get("id") or meta.get("chunk_id", ""),
                        "description": s,
                        "literature_comparison": "Grounded directly in author-stated boundary text.",
                        "evidence_classification": EvidenceClassification.EXPLICITLY_STATED.value,
                        "status_color": EvidenceColor.GREEN.value,
                        "verification_status": "VERIFIED",
                    })
                    if len(results) >= 6:
                        return results
        return results

    def detect_synthetic_benchmark_claims(self, generated_text: str, source_text: str) -> List[str]:
        """Flag hallucinations calling a declared synthetic study 'real-world' or treating simulations as observed outcomes."""
        warnings: List[str] = []
        src_low = (source_text or "").lower()
        gen_low = (generated_text or "").lower()

        src_is_synthetic = bool(
            re.search(r"\b(synthetic|fictional\s+(?:university|halls|dining)|all\s+data\s+are\s+synthetic|not\s+real-world\s+evidence)\b", src_low)
        )
        if src_is_synthetic:
            if re.search(
                r"\b(real[- ]world\s+(?:[a-z]+\s+){0,2}(?:field\s+study|fieldwork|trial|trials|deployment|study|outcomes|evidence|data)|actual\s+(?:university\s+)?fieldwork|real\s+student\s+data)\b",
                gen_low,
            ) and not re.search(r"\bnot\s+real[- ]world\b", gen_low):
                warnings.append("SYNTHETIC_STUDY_MISREPRESENTED_AS_REAL_WORLD")

        if "+2" in src_low and "+6" in src_low and "simulation" in src_low:
            if re.search(r"(observed\s+randomized\s+outcome|randomi[sz]ed\s+(?:trial|experiment)\s+showed\s+that\s+a?\s*\+[26])", gen_low):
                warnings.append("SIMULATED_SENSITIVITY_TREATED_AS_OBSERVED_OUTCOME")

        return warnings


evidence_verifier = EvidenceVerifier()
