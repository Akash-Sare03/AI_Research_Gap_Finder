from typing import TypedDict, List, Dict, Any, Optional
from langgraph.graph import StateGraph, END
import json
import time
from ..core.llm import LLMService
from ..retrieval.hybrid import HybridRetriever
from ..analysis.gap_detector import GapDetector
from ..analysis.limitation_detector import LimitationDetector
from ..security.agent_permissions import agent_security
from ..security.input_guard import input_guard
from ..security.output_validator import output_guard
from ..security.prompt_injection import prompt_injection_detector
from ..security.retrieval_guard import retrieval_guard
from ..security.security_config import security_config

# Correct import for MemorySaver
try:
    from langgraph.checkpoint.memory import MemorySaver
except ImportError:
    try:
        from langgraph.checkpoint import MemorySaver
    except ImportError:
        class MemorySaver:
            def __init__(self):
                self.checkpoints = {}

            def save(self, config, state):
                thread_id = config.get("configurable", {}).get("thread_id", "default")
                self.checkpoints[thread_id] = state
                return {"checkpoint_id": f"checkpoint_{len(self.checkpoints)}"}

            def load(self, config):
                thread_id = config.get("configurable", {}).get("thread_id", "default")
                return self.checkpoints.get(thread_id, {})


class ResearchState(TypedDict):
    query: str
    user_id: str
    papers: List[Dict[str, Any]]
    retrieved_chunks: List[Dict[str, Any]]
    paper_analysis: List[Dict[str, Any]]
    gaps: List[Dict[str, Any]]
    rejected_gaps: List[Dict[str, Any]]
    agent_disagreements: List[Dict[str, Any]]
    response: str
    iteration: int
    needs_web_search: bool
    query_analysis: str
    critique: str
    retrieved_at_iteration: int
    started_at: float
    api_key: Optional[str]


class ResearchAgent:
    """LangGraph-based research agent with least-privilege controls, user isolation, and timeouts."""

    def __init__(self, retriever: Optional[HybridRetriever] = None, llm: Optional[LLMService] = None):
        self.llm = llm or LLMService()
        self.retriever = retriever or HybridRetriever()
        self.gap_detector = GapDetector()
        self.limitation_detector = LimitationDetector()
        self.memory = MemorySaver()
        self.graph = self._build_graph()
        self.app = self.graph.compile(checkpointer=self.memory)

    def _build_graph(self):
        """Build the research workflow graph."""
        graph = StateGraph(ResearchState)

        graph.add_node("understand_query", self._understand_query)
        graph.add_node("retrieve_evidence", self._retrieve_evidence)
        graph.add_node("analyze_papers", self._analyze_papers)
        graph.add_node("detect_gaps", self._detect_gaps)
        graph.add_node("critic", self._critic)
        graph.add_node("generate_response", self._generate_response)

        graph.set_entry_point("understand_query")
        graph.add_edge("understand_query", "retrieve_evidence")
        graph.add_edge("retrieve_evidence", "analyze_papers")
        graph.add_edge("analyze_papers", "detect_gaps")
        graph.add_edge("detect_gaps", "critic")

        graph.add_conditional_edges(
            "critic",
            self._should_continue,
            {
                "continue": "retrieve_evidence",
                "end": "generate_response",
            },
        )

        graph.add_edge("generate_response", END)
        return graph

    def _check_timeout(self, state: ResearchState):
        elapsed = time.time() - float(state.get("started_at", time.time()))
        if elapsed > security_config.AGENT_TIMEOUT_SECONDS:
            raise TimeoutError(f"ResearchAgent exceeded max execution timeout of {security_config.AGENT_TIMEOUT_SECONDS}s.")

    def _understand_query(self, state: ResearchState) -> ResearchState:
        """Understand and classify the query."""
        user_id = state.get("user_id", "guest")
        agent_security.authorize_tool_or_operation("understand_query", "classify_query", "llm_reasoning", user_id=user_id)
        self._check_timeout(state)

        prompt = f"""Analyze this research query and identify what information is needed:

        Query: {state['query']}

        What kind of analysis is required?
        - Paper comparison
        - Limitation identification
        - Gap detection
        - Methodological analysis
        - Dataset analysis
        - Cross-paper patterns

        Provide your analysis:
        """
        response = self.llm.generate(prompt, temperature=0.1, api_key=state.get("api_key"))
        state["query_analysis"] = agent_security.sanitize_inter_agent_payload(response, "understand_query", user_id=user_id)
        state["iteration"] = state.get("iteration", 0) + 1
        return agent_security.validate_shared_state(state)

    def _retrieve_evidence(self, state: ResearchState) -> ResearchState:
        """Retrieve evidence strictly from user-authorized papers."""
        user_id = state.get("user_id", "guest")
        agent_security.authorize_tool_or_operation("retrieve_evidence", "hybrid_retrieve", "hybrid_retriever", user_id=user_id)
        self._check_timeout(state)

        queries = self._generate_search_queries(state["query"], api_key=state.get("api_key"))

        all_chunks = []
        seen_ids = set()

        for query in queries:
            chunks = self.retriever.retrieve(query, top_k=5, user_id=user_id)
            for chunk in chunks:
                if chunk["id"] not in seen_ids:
                    seen_ids.add(chunk["id"])
                    all_chunks.append(chunk)

        if all_chunks:
            paper_groups: Dict[str, List[Dict[str, Any]]] = {}
            for chunk in all_chunks:
                paper_id = chunk["metadata"].get("paper_id", "unknown")
                paper_groups.setdefault(paper_id, []).append(chunk)

            balanced_chunks = []
            for paper_id, chunks in list(paper_groups.items())[: security_config.MAX_PAPERS_PER_AGENT_RUN]:
                balanced_chunks.extend(chunks[:3])

            validated = retrieval_guard.authorize_paper_chunks(balanced_chunks, user_id=user_id)
            state["retrieved_chunks"] = validated.authorized_chunks
        else:
            state["retrieved_chunks"] = []

        state["retrieved_at_iteration"] = state["iteration"]
        return agent_security.validate_shared_state(state)

    def _generate_search_queries(self, query: str, api_key: Optional[str] = None) -> List[str]:
        """Generate multiple search queries for better coverage."""
        prompt = f"""Generate 3-5 search queries to find evidence for this research question:

        Query: {query}

        Focus on retrieving information about:
        - Methodology and experimental setup
        - Datasets used
        - Limitations mentioned
        - Future work directions
        - Results and findings

        Format: Return ONLY the queries, one per line.
        """
        try:
            response = self.llm.generate(prompt, temperature=0.3, api_key=api_key)
        except Exception:
            return [query]
        queries = [query]
        lines = response.strip().split("\n")
        for line in lines[:3]:
            if line.strip() and len(line.strip()) > 5:
                queries.append(line.strip())
        return queries

    def _analyze_papers(self, state: ResearchState) -> ResearchState:
        """Analyze retrieved chunks from papers."""
        user_id = state.get("user_id", "guest")
        agent_security.authorize_tool_or_operation("analyze_papers", "extract_limitations", "limitation_detector", user_id=user_id)
        self._check_timeout(state)

        if not state["retrieved_chunks"]:
            state["paper_analysis"] = []
            return state

        chunks_by_paper: Dict[str, List[Dict[str, Any]]] = {}
        for chunk in state["retrieved_chunks"]:
            paper_id = chunk["metadata"].get("paper_id", "unknown")
            chunks_by_paper.setdefault(paper_id, []).append(chunk)

        analyses = []
        api_key = state.get("api_key")
        for paper_id, chunks in list(chunks_by_paper.items())[: security_config.MAX_PAPERS_PER_AGENT_RUN]:
            paper_text = "\n".join([c["text"] for c in chunks])
            framed_text = prompt_injection_detector.frame_untrusted_context(paper_text[:2000], tag="untrusted_document_data")

            analysis = self.limitation_detector.analyze_paper(paper_text, paper_id)
            methodology = self._extract_methodology(framed_text, api_key=api_key)
            dataset = self._extract_dataset(framed_text, api_key=api_key)
            results = self._extract_results(framed_text, api_key=api_key)

            analysis.update(
                {
                    "methodology": methodology,
                    "dataset": dataset,
                    "results": results,
                    "chunks": chunks,
                    "paper_id": paper_id,
                }
            )
            analyses.append(agent_security.sanitize_inter_agent_payload(analysis, "analyze_papers", user_id=user_id))

        state["paper_analysis"] = analyses
        return agent_security.validate_shared_state(state)

    def _extract_methodology(self, text: str, api_key: Optional[str] = None) -> str:
        prompt = f"""Extract the methodology from this research paper excerpt (passive evidence only):

        {text}

        Provide a brief summary of the methodology.
        """
        try:
            return self.llm.generate(prompt, temperature=0.1, api_key=api_key)
        except Exception:
            return "Methodology could not be extracted"

    def _extract_dataset(self, text: str, api_key: Optional[str] = None) -> str:
        prompt = f"""Extract the dataset information from this research paper excerpt (passive evidence only):

        {text}

        Provide details about:
        - Dataset name(s)
        - Size
        - Source
        - Characteristics
        """
        try:
            return self.llm.generate(prompt, temperature=0.1, api_key=api_key)
        except Exception:
            return "Dataset could not be extracted"

    def _extract_results(self, text: str, api_key: Optional[str] = None) -> str:
        prompt = f"""Extract key results from this research paper excerpt (passive evidence only):

        {text}

        Provide key findings and metrics.
        """
        try:
            return self.llm.generate(prompt, temperature=0.1, api_key=api_key)
        except Exception:
            return "Results could not be extracted"

    def _detect_gaps(self, state: ResearchState) -> ResearchState:
        """Detect research gaps."""
        user_id = state.get("user_id", "guest")
        agent_security.authorize_tool_or_operation("detect_gaps", "detect_research_gaps", "gap_detector", user_id=user_id)
        self._check_timeout(state)

        if not state["paper_analysis"]:
            state["gaps"] = []
            return state

        gaps = self.gap_detector.detect_gaps(state["paper_analysis"])
        state["gaps"] = agent_security.sanitize_inter_agent_payload(gaps, "detect_gaps", user_id=user_id)
        return agent_security.validate_shared_state(state)

    def _critic(self, state: ResearchState) -> ResearchState:
        """Critique and verify findings."""
        user_id = state.get("user_id", "guest")
        agent_security.authorize_tool_or_operation("critic", "audit_claims", "llm_reasoning", user_id=user_id)
        self._check_timeout(state)

        if not state["paper_analysis"] and not state["gaps"]:
            state["critique"] = "No evidence found. Need more retrieval."
            state["needs_web_search"] = True
            return state

        prompt = f"""Critique the following research analysis:

        Query: {state['query']}

        Paper Analyses: {json.dumps(state['paper_analysis'], default=str, indent=2)[:3000]}

        Identified Gaps: {json.dumps(state['gaps'], default=str, indent=2)[:2000]}

        Evaluate:
        1. Are there any unsupported claims?
        2. Is enough evidence provided?
        3. Are inferences clearly labeled?
        4. Are citations accurate?
        5. What information is missing?

        Provide your critique:
        """
        critique = self.llm.generate(prompt, temperature=0.1, api_key=state.get("api_key"))
        state["critique"] = agent_security.sanitize_inter_agent_payload(critique, "critic", user_id=user_id)

        # Reject gaps that have insufficient paper evidence and preserve explicit disagreements
        accepted_gaps: List[Dict[str, Any]] = []
        rejected_gaps = list(state.get("rejected_gaps", []))
        disagreements = list(state.get("agent_disagreements", []))
        for g in state.get("gaps", []):
            has_ev = bool(g.get("evidence"))
            if not has_ev and g.get("confidence", "low") == "low":
                rejected_gaps.append({
                    "description": g.get("description", ""),
                    "category": g.get("category", "General"),
                    "rejection_reason": "Unsupported by retrieved paper chunks.",
                })
            else:
                accepted_gaps.append(g)
        state["gaps"] = accepted_gaps
        state["rejected_gaps"] = rejected_gaps
        if "unsupported" in critique.lower() or "not enough evidence" in critique.lower():
            disagreements.append({
                "stage": f"critic_round_{state.get('iteration', 0)}",
                "challenger": "critic",
                "target": "detect_gaps",
                "note": state["critique"][:300],
            })
        state["agent_disagreements"] = disagreements

        max_loops = min(3, security_config.MAX_AGENT_STEPS)
        if "not enough evidence" in critique.lower() and state["iteration"] < max_loops:
            state["needs_web_search"] = True
            state["iteration"] = state.get("iteration", 0) + 1
        else:
            state["needs_web_search"] = False

        return agent_security.validate_shared_state(state)

    def _should_continue(self, state: ResearchState) -> str:
        """Determine if research should continue."""
        max_loops = min(3, security_config.MAX_AGENT_STEPS)
        if state.get("needs_web_search", False) and state.get("iteration", 0) < max_loops:
            return "continue"
        return "end"

    def _generate_response(self, state: ResearchState) -> ResearchState:
        """Generate final research response with output guardrail validation."""
        user_id = state.get("user_id", "guest")
        agent_security.authorize_tool_or_operation("generate_response", "synthesize_response", "llm_reasoning", user_id=user_id)
        self._check_timeout(state)

        prompt = self._build_response_prompt(state)
        raw_response = self.llm.generate(prompt, temperature=0.1, api_key=state.get("api_key"))
        formatted_response = self._format_response(raw_response, state)

        validated = output_guard.validate_llm_response(
            formatted_response,
            source_chunks=state.get("retrieved_chunks", []),
            source_layer="inferred",
            user_id=user_id,
        )
        state["response"] = validated.sanitized_text
        return state

    def _build_response_prompt(self, state: ResearchState) -> str:
        """Build prompt for final response."""
        return f"""Generate a research analysis based on the following:

        Query: {state['query']}

        Paper Analyses:
        {json.dumps(state['paper_analysis'], default=str, indent=2)[:3000]}

        Identified Gaps:
        {json.dumps(state['gaps'], default=str, indent=2)[:2000]}

        Critique:
        {state.get('critique', 'No critique available')}

        Instructions:
        1. Answer the query directly
        2. Cite specific papers and pages for all claims
        3. Distinguish between explicit statements and inferences
        4. Identify common patterns and limitations
        5. Suggest specific research gaps
        6. Provide potential research directions
        7. Be concise but comprehensive

        Format the response with:
        - ## Answer
        - ## Evidence
        - ## Limitations
        - ## Research Gaps
        - ## Future Directions
        - ## Sources
        """

    def _format_response(self, response: str, state: ResearchState) -> str:
        """Format final response with proper citations."""
        citations = []
        for chunk in state["retrieved_chunks"][:10]:
            citations.append(
                {
                    "paper": chunk["metadata"].get("paper_id", "unknown"),
                    "page": chunk["metadata"].get("page_number", "unknown"),
                    "text": chunk["text"][:200] + "...",
                }
            )

        formatted = response + "\n\n## Sources\n\n"
        for i, citation in enumerate(citations, 1):
            formatted += f"{i}. Paper: {citation['paper']} (Page {citation['page']})\n"
            formatted += f"   {citation['text']}\n\n"
        return formatted

    def run(
        self,
        query: str,
        thread_id: str = "default",
        user_id: Optional[str] = None,
        api_key: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Run the research agent with input guardrails, recursion limits, and user workspace isolation."""
        eff_user = retrieval_guard.normalize_user_scope(user_id)
        in_res = input_guard.validate_query(query, user_id=eff_user, field_name="analyze_query")
        if not in_res.allowed:
            return {
                "query": query,
                "response": in_res.block_reason,
                "gaps": [],
                "paper_analysis": [],
                "citations": [],
                "total_papers": 0,
                "total_chunks": 0,
                "blocked": True,
            }

        scoped_thread = f"{retrieval_guard.build_user_cache_scope(eff_user)}_{thread_id}"
        initial_state: ResearchState = {
            "query": in_res.sanitized_text,
            "user_id": eff_user,
            "papers": [],
            "retrieved_chunks": [],
            "paper_analysis": [],
            "gaps": [],
            "rejected_gaps": [],
            "agent_disagreements": [],
            "response": "",
            "iteration": 0,
            "needs_web_search": False,
            "query_analysis": "",
            "critique": "",
            "retrieved_at_iteration": 0,
            "started_at": time.time(),
            "api_key": api_key,
        }

        config = {
            "configurable": {"thread_id": scoped_thread},
            "recursion_limit": security_config.MAX_AGENT_STEPS,
        }

        try:
            result = self.app.invoke(initial_state, config)
        except Exception as e:
            return {
                "query": query,
                "response": f"Analysis paused safely: {str(e)}",
                "gaps": [],
                "rejected_gaps": [],
                "agent_disagreements": [],
                "paper_analysis": [],
                "citations": [],
                "total_papers": 0,
                "total_chunks": 0,
            }

        return {
            "query": query,
            "response": result.get("response", "No response generated"),
            "gaps": result.get("gaps", []),
            "rejected_gaps": result.get("rejected_gaps", []),
            "agent_disagreements": result.get("agent_disagreements", []),
            "paper_analysis": result.get("paper_analysis", []),
            "citations": self._extract_citations(result),
            "total_papers": len(result.get("paper_analysis", [])),
            "total_chunks": len(result.get("retrieved_chunks", [])),
        }

    def _extract_citations(self, state: ResearchState) -> List[Dict[str, Any]]:
        """Extract citations from research results."""
        citations = []
        for chunk in state.get("retrieved_chunks", [])[:10]:
            citations.append(
                {
                    "paper_id": chunk["metadata"].get("paper_id", "unknown"),
                    "page": chunk["metadata"].get("page_number", "unknown"),
                    "text": chunk["text"][:200] + "...",
                }
            )
        return citations
