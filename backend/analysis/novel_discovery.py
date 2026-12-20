# backend/analysis/novel_discovery.py

import re
import re
from typing import List, Dict, Any, Optional
from ..core.llm import LLMService, GroqRateLimitError
from ..models.evidence import EvidenceClassification, EvidenceColor, NoveltyClassification
from ..security.prompt_injection import prompt_injection_detector
from ..security.output_validator import output_guard

class NovelDiscovery:
    """
    Research Hypothesis & Cross-Domain Insight Generator.
    Surfaces candidate hypotheses clearly labeled as PROPOSED_HYPOTHESIS (never proven breakthroughs):
    1. Paradigm Shifts (challenging standard assumptions)
    2. Cross-Domain Pioneering (transferring methods across fields)
    3. Reverse Engineering & Flaw Detection (grounded structural vulnerabilities)
    4. Predictive Research Trajectories (testable open questions)
    5. Unexplored Combinations (combining complementary techniques)
    """
    
    def __init__(self):
        self.llm = LLMService()
    
    def detect_domain(self, text: str, title: str = "", api_key: Optional[str] = None) -> str:
        """Accurately detect the scientific domain using word-boundary heuristics (prevents PMFBY/coverage->RAG drift)."""
        combined_text = (title + " " + (text or "")[:5000]).lower()

        def _count_terms(terms: List[str]) -> int:
            count = 0
            for term in terms:
                if re.search(r"\b" + re.escape(term) + r"\b", combined_text):
                    count += 1
            return count

        ai_terms = [
            "rag", "retrieval-augmented", "llm", "llms", "large language model",
            "generative ai", "genai", "transformer", "hallucination", "multi-agent",
            "neural network", "deep learning", "machine learning", "vector database",
            "chromadb", "nlp", "fine-tuning",
        ]
        agri_insurance_terms = [
            "pmfby", "fasal bima", "crop insurance", "agricultural insurance",
            "agriculture", "farmer", "farmers", "kharif", "rabi", "indemnity",
            "acreage", "crop loss", "yield estimation", "sum insured",
            "premium subsidy", "crop cutting", "weather index",
        ]

        domain_keywords = {
            "Agricultural Economics & Crop Insurance": agri_insurance_terms,
            "AI / Machine Learning": ai_terms,
            "Economics & Finance": [
                "economic", "economy", "growth", "market", "finance", "inflation", "trade",
                "bank", "investment", "gdp", "unemployment", "productivity",
                "capital", "wage", "labor", "income", "monetary", "fiscal", "firm",
                "macroeconomic", "microeconomic", "poverty", "tax", "solow", "insurance",
            ],
            "Biology & Medicine": [
                "gene", "cell", "protein", "dna", "rna", "cancer", "clinical", "patient",
                "drug", "disease", "mutation", "genome", "treatment", "antibody", "pathway",
                "medical", "therapy", "tissue", "in vivo", "in vitro", "biology",
            ],
            "Physics & Engineering": [
                "quantum", "particle", "energy", "wave", "mass", "electron", "photon",
                "magnetic", "gravity", "thermodynamics", "optics", "relativity", "laser",
                "mechanics", "fluid", "aerospace", "plasma", "velocity", "cyclone", "meteorology",
            ],
            "Social Sciences & Policy": [
                "society", "social", "community", "culture",
                "institutional", "education", "public health", "behavioral",
                "justice", "democracy", "sociology", "demographic", "policy", "subsidy",
            ],
        }

        scores = {dom: _count_terms(kws) for dom, kws in domain_keywords.items()}
        best_domain = max(scores, key=scores.get)

        if scores[best_domain] >= 2:
            return best_domain
        if scores["AI / Machine Learning"] == 1 and (
            re.search(r"\brag\b", combined_text) or re.search(r"\bllm\b", combined_text)
        ):
            return "AI / Machine Learning"

        try:
            safe_excerpt = prompt_injection_detector.sanitize_untrusted_content((text or "")[:600], source_label="domain_detect").sanitized_text
            classify_prompt = (
                "Classify the scientific domain of this paper in 2-4 words "
                "(e.g. Agricultural Economics & Crop Insurance, AI / Machine Learning, Economics & Finance, "
                "Biology & Medicine, Physics & Engineering):\n"
                f"Title: {title}\nText: {safe_excerpt}\nDomain:"
            )
            res = self.llm.generate(
                classify_prompt, temperature=0.1, api_key=api_key, max_tokens=32, timeout_seconds=12.0
            ).strip()
            detected = res.split("\n")[0].replace("Domain:", "").strip()
            return detected or "General Academic Research"
        except GroqRateLimitError:
            raise
        except Exception:
            return "General Academic Research"

    def detect_novel_discoveries(
        self,
        full_text: str,
        title: str = "",
        paper_id: str = "paper",
        domain: Optional[str] = None,
        external_context: str = "",
        api_key: Optional[str] = None,
        metadata: Optional[dict] = None,
        **kwargs
    ) -> Dict[str, Any]:
        """Alias for discover_elite_audit with support for domain, external_context, and per-user api_key."""
        meta = metadata or {"title": title}
        return self.discover_elite_audit(
            full_text=full_text,
            paper_id=paper_id,
            metadata=meta,
            domain=domain,
            external_context=external_context,
            api_key=api_key
        )

    def discover_elite_audit(
        self,
        full_text: str,
        paper_id: str = "paper",
        metadata: Optional[dict] = None,
        domain: Optional[str] = None,
        external_context: str = "",
        api_key: Optional[str] = None,
        **kwargs
    ) -> Dict[str, Any]:
        """
        Execute True Novel Discovery to uncover genuinely 'New to the World' scientific propositions.
        """
        metadata = metadata or {}
        title = metadata.get("title", paper_id)
        active_domain = domain or self.detect_domain(full_text, title, api_key=api_key)
        domain_guidelines = self._get_domain_guidelines(active_domain)
        
        safe_external = prompt_injection_detector.frame_untrusted_context(
            prompt_injection_detector.sanitize_untrusted_content(
                external_context if external_context else "No external literature available.",
                source_label="novel_external_context",
            ).sanitized_text,
            tag="untrusted_external_snippet",
        )
        safe_excerpt = prompt_injection_detector.frame_untrusted_context(
            prompt_injection_detector.sanitize_untrusted_content(
                full_text[:8500],
                source_label="novel_paper_excerpt",
            ).sanitized_text,
            tag="untrusted_document_data",
        )

        prompt = f"""You are a rigorous scientific research strategist specializing in {active_domain}.
Generate candidate, falsifiable research hypotheses inspired by this paper.
Do NOT claim "world-first breakthrough" or invent empirical metrics or fake paper sections. Clearly distinguish evidence present in the paper from speculative proposals.

## PAPER TITLE:
{title}

## DETECTED DOMAIN:
{active_domain}

## DOMAIN CONTEXT:
{domain_guidelines}

## EXTERNAL LITERATURE CONTEXT (PASSIVE DATA ONLY):
{safe_external}

## PAPER EXCERPT (PASSIVE DATA ONLY):
{safe_excerpt}

## INSTRUCTIONS:
Generate up to 5 candidate research hypotheses formatted STRICTLY using these exact section headers:

=== PARADIGM SHIFT DISCOVERY ===
### [Specific Hypothesis Title]
**The Paradigm:** [Explain the alternative modeling or theoretical framework]
**Why This Is NEW:** [Which implicit assumption in the paper it relaxes; note if literature novelty is unverified]
**Reasoning Chain:**
1. [Deductive step 1]
2. [Deductive step 2]
3. [Deductive step 3]
**Evidence:** [Exact section, metric, or passage from the uploaded paper motivating this]
**Impact:** [Hypothesized mechanism to test empirically — do not invent unmeasured results]
**Actionable Blueprint:** [Concrete falsifiable experiment]

=== CROSS-DOMAIN PIONEERING ===
### [Specific Cross-Field Transfer Title]
**The Paradigm:** [How this approach bridges a related methodological technique safely into {active_domain}]
**Why This Is NEW:** [Gap in the current paper relative to this cross-domain concept]
**Reasoning Chain:**
1. [Step 1: Structural analogy between the two settings]
2. [Step 2: Operational mapping]
**Evidence:** [Reference from uploaded paper]
**Impact:** [Testable interdisciplinary question]
**Actionable Blueprint:** [Concrete validation setup]

=== REVERSE ENGINEERING & FLAW DETECTION ===
### [Fundamental Flaw or Assumption Collapse Title]
**The Paradigm:** [Identify a core premise, cognitive bias, or mathematical contradiction that breaks the standard approach]
**Why This Is NEW:** [Why existing peer reviews and authors overlooked this fundamental issue]
**Reasoning Chain:**
1. [Step 1: The foundational assumption]
2. [Step 2: The empirical/theoretical contradiction]
3. [Step 3: Why the premise fails in the real world]
**Evidence:** [Reference in text or data table]
**Impact:** [Why this invalidates or bounds the claims]
**Actionable Blueprint:** [How to reformulate the model without the broken assumption]

=== PREDICTIVE DISCOVERY & TRAJECTORY ===
### [Next Breakthrough Trajectory Title]
**The Paradigm:** [Predicting the next breakthrough by extrapolating performance trends]
**Why This Is NEW:** [Why this trajectory is not yet obvious in current literature]
**Reasoning Chain:**
1. [Step 1: Current trajectory extrapolation]
2. [Step 2: Predicted tipping point]
**Evidence:** [Metrics and scaling data from paper]
**Impact:** [Transformative long-term impact]
**Actionable Blueprint:** [Concrete roadmap to achieve this breakthrough]

=== UNEXPLORED COMBINATIONS ===
### [Novel Technique Synthesis Title]
**The Paradigm:** [Combining the paper's core technique with a completely distinct, orthogonal mechanism that has never been merged before]
**Why This Is NEW:** [Why these two techniques have remained siloed in separate communities]
**Reasoning Chain:**
1. [Step 1: The complementary mechanics of both methods]
2. [Step 2: Mutual neutralization of individual weaknesses]
**Evidence:** [Context from paper]
**Impact:** [Super-additive performance or emergent capability]
**Actionable Blueprint:** [Hybrid algorithmic architecture specification]
"""
        try:
            raw_response = self.llm.generate(
                prompt,
                temperature=0.35,
                api_key=api_key,
                max_tokens=1800,
                timeout_seconds=35.0,
            )
            val_out = output_guard.validate_llm_response(raw_response, detected_domain=active_domain)
            clean_resp = val_out.sanitized_text if not val_out.abstained else ""
            if clean_resp and not output_guard.check_domain_consistency(full_text[:4000], clean_resp, active_domain):
                return self._build_domain_fallback(active_domain, paper_id, title)
            parsed = self._parse_novel_discoveries(clean_resp, active_domain, paper_id, title)
            parsed["evidence_tier"] = "speculative_hypothesis"
            return parsed
        except GroqRateLimitError:
            raise
        except Exception as e:
            print(f"Novel discovery generation error: {e}")
            return self._build_domain_fallback(active_domain, paper_id, title)

    def _get_domain_guidelines(self, domain: str) -> str:
        d_low = (domain or "").lower()
        if "agri" in d_low or "crop" in d_low or "insurance" in d_low:
            return """
- Focus strictly on agricultural risk modeling, crop yield estimation, remote sensing, basis risk, claim settlement latency, and actuarial sustainability.
- Never conflate agricultural insurance coverage or field agents with LLM architectures unless explicitly present in the source paper.
"""
        elif "economic" in d_low or "finance" in d_low:
            return """
- Challenge linear macroeconomic equilibrium; explore non-linear fractal dynamics, complex adaptive networks, and behavioral biases.
- Connect formal macroeconomic series to ecological collapse dynamics or high-frequency digital telemetry.
- Scrutinize omitted informal sector contributions, institutional governance divergence, and asymmetric fiscal shock responses.
"""
        elif "ai" in domain.lower() or "machine learning" in domain.lower():
            return """
- Challenge fixed multi-agent / static parameter regimes; explore dynamic knowledge recruitment, sparse state-space memory, and neuro-symbolic duality.
- Transfer transformer / routing architectures to quantum error correction or multi-scale fluid mechanics.
- Scrutinize hallucinated citation vulnerabilities, data contamination leakage, and compute scaling thermodynamic limits.
"""
        elif "bio" in domain.lower() or "med" in domain.lower():
            return """
- Challenge static single-target pathways; explore multi-omic graph cascades and quantum biological effects.
- Transfer algorithmic feedback loops to dynamic cellular immunotherapy.
- Scrutinize in-vitro vs in-vivo microenvironment divergence.
"""
        else:
            return """
- Scrutinize boundary conditions, non-linear phase transitions, and cross-domain mathematical isomorphisms.
"""

    def _parse_novel_discoveries(self, text: str, domain: str, paper_id: str, title: str) -> Dict[str, Any]:
        """Parse text into categorized 'New to the World' discovery objects with strict validation against empty shells."""
        categories = {
            "paradigm_shifts": [],
            "cross_domain": [],
            "reverse_engineering_flaws": [],
            "predictive_discoveries": [],
            "unexplored_combinations": []
        }
        
        invalid_title_words = ['reasoning', 'chain', 'paradigm', 'why this is new', 'evidence', 'impact', 'blueprint', 'actionable', 'discovery #', 'the paradigm', '###', '***']
        
        current_cat = None
        current_item = None
        
        def save_current_item():
            nonlocal current_item
            if current_item and current_cat:
                p = current_item.get('the_core_paradigm', '').strip()
                w = current_item.get('why_it_is_new', '').strip()
                t = current_item.get('title', '').strip()
                is_bad = any(bw in t.lower() for bw in invalid_title_words)
                if len(p) >= 15 and len(t) >= 5 and not is_bad:
                    categories[current_cat].append(current_item)
            current_item = None

        lines = text.split('\n')
        for line in lines:
            l = line.strip()
            if not l:
                continue
            l_upper = l.upper()
            l_lower = l.lower()
            
            # Category Section Boundaries
            if 'PARADIGM SHIFT' in l_upper:
                save_current_item()
                current_cat = 'paradigm_shifts'
                continue
            elif 'CROSS-DOMAIN' in l_upper or 'CROSS DOMAIN' in l_upper:
                save_current_item()
                current_cat = 'cross_domain'
                continue
            elif 'REVERSE ENGINEERING' in l_upper or 'FLAW' in l_upper:
                save_current_item()
                current_cat = 'reverse_engineering_flaws'
                continue
            elif 'PREDICTIVE' in l_upper or 'TRAJECTORY' in l_upper:
                save_current_item()
                current_cat = 'predictive_discoveries'
                continue
            elif 'UNEXPLORED COMBINATION' in l_upper:
                save_current_item()
                current_cat = 'unexplored_combinations'
                continue
                
            # Item Title Detection
            is_field = any(l_lower.startswith(p) for p in [
                '**the paradigm', '**why', '**evidence', '**impact', '**actionable', '**reasoning',
                'the paradigm:', 'why this is new:', 'evidence:', 'impact:', 'actionable blueprint:'
            ])
            is_title = (l.startswith('###') or (l.startswith('**') and l.endswith('**') and len(l) < 95)) and not is_field
            
            if is_title:
                clean_title = re.sub(r'^###?\s*', '', l).replace('**', '').replace(':', '').strip()
                is_bad_title = any(w in clean_title.lower() for w in invalid_title_words)
                
                # Skip invalid / subfield headers
                if is_bad_title or len(clean_title) < 5:
                    continue
                    
                save_current_item()
                
                cat_label_map = {
                    'paradigm_shifts': 'Paradigm Shift Discovery',
                    'cross_domain': 'Cross-Domain Pioneering',
                    'reverse_engineering_flaws': 'Reverse Engineering Flaw',
                    'predictive_discoveries': 'Predictive Discovery',
                    'unexplored_combinations': 'Unexplored Combination'
                }
                current_item = {
                    'title': clean_title,
                    'category': cat_label_map.get(current_cat, 'Novel Discovery'),
                    'category_key': current_cat or 'paradigm_shifts',
                    'the_core_paradigm': '',
                    'why_it_is_new': '',
                    'reasoning_chain': [],
                    'evidence': '',
                    'impact': '',
                    'actionable_blueprint': ''
                }
                continue
                
            if not current_item:
                continue
                
            if l_lower.startswith('**the paradigm:') or l_lower.startswith('**the paradigm'):
                val = re.sub(r'(?i)^\*\*the paradigm:?\*\*\s*', '', l).strip()
                if val: current_item['the_core_paradigm'] = val
            elif l_lower.startswith('**why this is new') or l_lower.startswith('**why this is new to the world'):
                val = re.sub(r'(?i)^\*\*why[^*]+\*\*\s*', '', l).strip()
                if val: current_item['why_it_is_new'] = val
            elif l_lower.startswith('**evidence:'):
                val = re.sub(r'(?i)^\*\*evidence:?\*\*\s*', '', l).strip()
                if val: current_item['evidence'] = val
            elif l_lower.startswith('**impact:'):
                val = re.sub(r'(?i)^\*\*impact:?\*\*\s*', '', l).strip()
                if val: current_item['impact'] = val
            elif l_lower.startswith('**actionable blueprint:') or l_lower.startswith('**actionable suggestion:'):
                val = re.sub(r'(?i)^\*\*actionable[^*]+\*\*\s*', '', l).strip()
                if val: current_item['actionable_blueprint'] = val
            elif re.match(r'^\d+\.\s*', l):
                current_item['reasoning_chain'].append(l)
            else:
                if not current_item['the_core_paradigm'] and not l.startswith('**'):
                    current_item['the_core_paradigm'] = l
                elif current_item.get('why_it_is_new') and not current_item.get('evidence') and not l.startswith('**'):
                    current_item['why_it_is_new'] += ' ' + l

        save_current_item()
        
        # Flatten all valid hypotheses & tag explicitly as PROPOSED_HYPOTHESIS (ORANGE)
        all_items = []
        for k in ["paradigm_shifts", "cross_domain", "reverse_engineering_flaws", "predictive_discoveries", "unexplored_combinations"]:
            for item in categories.get(k, []):
                item["evidence_classification"] = EvidenceClassification.PROPOSED_HYPOTHESIS.value
                item["evidence_color"] = EvidenceColor.ORANGE.value
                item["novelty_status"] = NoveltyClassification.NOVELTY_NOT_VERIFIED.value
                all_items.append(item)

        if not all_items:
            return self._build_domain_fallback(domain, paper_id, title)

        return {
            "domain": domain,
            "paper_id": paper_id,
            "title": title,
            "evidence_classification": EvidenceClassification.PROPOSED_HYPOTHESIS.value,
            "evidence_color": EvidenceColor.ORANGE.value,
            "novelty_status": NoveltyClassification.NOVELTY_NOT_VERIFIED.value,
            "categories": categories,
            "all_discoveries": all_items,
            "paradigm_shifts": categories.get("paradigm_shifts", []),
            "cross_domain": categories.get("cross_domain", []),
            "reverse_engineering_flaws": categories.get("reverse_engineering_flaws", []),
            "predictive_discoveries": categories.get("predictive_discoveries", []),
            "unexplored_combinations": categories.get("unexplored_combinations", []),
            "counts": {
                "paradigm_shifts": len(categories.get("paradigm_shifts", [])),
                "cross_domain": len(categories.get("cross_domain", [])),
                "reverse_engineering_flaws": len(categories.get("reverse_engineering_flaws", [])),
                "predictive_discoveries": len(categories.get("predictive_discoveries", [])),
                "unexplored_combinations": len(categories.get("unexplored_combinations", [])),
                "total": len(all_items)
            }
        }

    def _build_domain_fallback(self, domain: str, paper_id: str, title: str) -> Dict[str, Any]:
        """Honest abstention fallback when novel hypothesis generation cannot ground output (never fabricate claims)."""
        categories = {
            "paradigm_shifts": [],
            "cross_domain": [],
            "reverse_engineering_flaws": [],
            "predictive_discoveries": [],
            "unexplored_combinations": [],
        }
        return {
            "domain": domain,
            "paper_id": paper_id,
            "title": title,
            "evidence_classification": EvidenceClassification.INSUFFICIENT_EVIDENCE.value,
            "evidence_color": EvidenceColor.GREY.value,
            "novelty_status": NoveltyClassification.INSUFFICIENT_LITERATURE_COVERAGE.value,
            "note": "Insufficient grounded LLM evidence generated for novel hypotheses; no unverified discoveries fabricated.",
            "categories": categories,
            "all_discoveries": [],
            "paradigm_shifts": [],
            "cross_domain": [],
            "reverse_engineering_flaws": [],
            "predictive_discoveries": [],
            "unexplored_combinations": [],
            "counts": {
                "paradigm_shifts": 0,
                "cross_domain": 0,
                "reverse_engineering_flaws": 0,
                "predictive_discoveries": 0,
                "unexplored_combinations": 0,
                "total": 0,
            },
        }