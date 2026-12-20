from typing import List, Dict, Any, Optional
from enum import Enum
from pydantic import BaseModel, Field


class EvidenceType(str, Enum):
    EXPLICIT = "explicit"          # Directly stated in paper
    INFERRED = "inferred"           # System reasoned from evidence
    CALCULATED = "calculated"       # Mathematical/statistical derivation
    EXTERNAL = "external"           # From external literature search
    DISCOVERED = "discovered"       # Proposed hypothesis / novelty candidate


class EvidenceClassification(str, Enum):
    EXPLICITLY_STATED = "EXPLICITLY_STATED"
    DIRECTLY_CALCULATED = "DIRECTLY_CALCULATED"
    REASONABLY_INFERRED = "REASONABLY_INFERRED"
    EXTERNAL_LITERATURE_SUPPORTED = "EXTERNAL_LITERATURE_SUPPORTED"
    PROPOSED_HYPOTHESIS = "PROPOSED_HYPOTHESIS"
    UNSUPPORTED = "UNSUPPORTED"
    INSUFFICIENT_EVIDENCE = "INSUFFICIENT_EVIDENCE"


class EvidenceColor(str, Enum):
    GREEN = "GREEN"    # Supported by source evidence or verified external literature
    BLUE = "BLUE"      # Independently calculated or derived
    YELLOW = "YELLOW"  # Reasonable inference
    ORANGE = "ORANGE"  # Proposed hypothesis
    GREY = "GREY"      # Unverified or insufficient evidence
    RED = "RED"        # Unsupported or rejected claim


CLASSIFICATION_COLOR_MAP: Dict[str, str] = {
    EvidenceClassification.EXPLICITLY_STATED.value: EvidenceColor.GREEN.value,
    EvidenceClassification.EXTERNAL_LITERATURE_SUPPORTED.value: EvidenceColor.GREEN.value,
    EvidenceClassification.DIRECTLY_CALCULATED.value: EvidenceColor.BLUE.value,
    EvidenceClassification.REASONABLY_INFERRED.value: EvidenceColor.YELLOW.value,
    EvidenceClassification.PROPOSED_HYPOTHESIS.value: EvidenceColor.ORANGE.value,
    EvidenceClassification.INSUFFICIENT_EVIDENCE.value: EvidenceColor.GREY.value,
    EvidenceClassification.UNSUPPORTED.value: EvidenceColor.RED.value,
}


class NoveltyClassification(str, Enum):
    EXISTING_CONCEPT_IDENTIFIED = "EXISTING_CONCEPT_IDENTIFIED"
    SIMILAR_PRIOR_WORK_FOUND = "SIMILAR_PRIOR_WORK_FOUND"
    POTENTIAL_RESEARCH_EXTENSION = "POTENTIAL_RESEARCH_EXTENSION"
    POTENTIALLY_UNDEREXPLORED = "POTENTIALLY_UNDEREXPLORED"
    NOVELTY_NOT_VERIFIED = "NOVELTY_NOT_VERIFIED"
    INSUFFICIENT_LITERATURE_COVERAGE = "INSUFFICIENT_LITERATURE_COVERAGE"


class HypothesisRejectionCategory(str, Enum):
    UNSUPPORTED_BY_SOURCE = "Unsupported by source"
    CONTRADICTS_SOURCE = "Contradicts source findings"
    DUPLICATE_OF_EXISTING = "Duplicate of existing concept"
    SCIENTIFICALLY_IMPLAUSIBLE = "Scientifically implausible"
    INSUFFICIENT_EXPERIMENTAL_DESIGN = "Insufficient experimental design"
    UNVERIFIABLE_NOVELTY = "Unverifiable novelty"
    REQUIRES_UNAVAILABLE_DATA = "Requires unavailable data"
    TOO_SPECULATIVE = "Too speculative"
    NEEDS_FURTHER_VALIDATION = "Potentially useful but needs further validation"


class Source(BaseModel):
    paper_id: str
    page_number: Optional[int] = None
    chunk_id: Optional[str] = None
    text: str
    section: Optional[str] = None
    table_or_figure: Optional[str] = None


class Evidence(BaseModel):
    type: EvidenceType
    description: str
    source: Optional[Source] = None
    reasoning: Optional[str] = None
    calculation: Optional[str] = None
    confidence: str  # low/medium/high


class ClaimRecord(BaseModel):
    """Structured evidence-grounded claim ledger item."""

    claim_id: str
    claim_text: str
    claim_category: str = "finding"  # fact, metric, statistical, limitation, methodology, gap, hypothesis, literature
    supporting_passage: str = ""
    source_document: str = ""
    page_number: Optional[int] = None
    section_heading: str = "Unknown"
    table_or_figure: Optional[str] = None
    chunk_id: Optional[str] = None
    evidence_classification: EvidenceClassification = EvidenceClassification.REASONABLY_INFERRED
    status_color: str = EvidenceColor.YELLOW.value
    confidence: str = "medium"
    verification_status: str = "UNVERIFIED"  # VERIFIED | PARTIALLY_GROUNDED | UNVERIFIED | REJECTED
    notes: str = ""


class InferredLimitationRecord(BaseModel):
    """Structured independently inferred limitation separated from author-stated claims."""

    title: str
    problematic_aspect: str
    supporting_evidence: str = ""
    page_number: Optional[int] = None
    section_heading: str = "Unknown"
    why_it_limits: str = ""
    confirmation_status: str = "suspected"  # confirmed | suspected
    establishing_experiment: str = ""
    reasoning_chain: List[str] = Field(default_factory=list)
    evidence_classification: EvidenceClassification = EvidenceClassification.REASONABLY_INFERRED
    status_color: str = EvidenceColor.YELLOW.value


class Finding(BaseModel):
    id: str
    title: str
    description: str
    evidence: List[Evidence]
    reasoning_chain: Optional[List[str]] = None
    confidence: str
    category: str  # limitation, gap, insight, improvement
    classification: Optional[EvidenceClassification] = None
    status_color: Optional[str] = None


class AnalysisReport(BaseModel):
    paper_id: str
    paper_metadata: Dict[str, Any]
    explicit_limitations: List[Finding]
    inferred_limitations: List[Finding]
    statistical_insights: List[Finding]
    research_gaps: List[Finding]
    novel_discoveries: List[Finding]
    suggested_improvements: List[Finding]
    external_sources: List[Dict[str, str]]
    reasoning_summary: str
    claim_records: List[ClaimRecord] = Field(default_factory=list)
