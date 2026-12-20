"""Layer 3 & 4 Dialog/Execution Guardrails: Multi-Agent least-privilege & execution limits."""

import re
import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Set

from .audit_logger import audit_logger
from .prompt_injection import prompt_injection_detector
from .security_config import security_config


@dataclass(frozen=True)
class AgentRolePolicy:
    agent_name: str
    allowed_operations: Set[str]
    allowed_tools: Set[str]
    can_modify_security_policy: bool = False
    max_input_chars: int = 12000


# Least-privilege role matrix across all ScrutinAI agents
AGENT_POLICY_MATRIX: Dict[str, AgentRolePolicy] = {
    # ResearchAgent (LangGraph state machine) nodes
    "understand_query": AgentRolePolicy(
        agent_name="understand_query",
        allowed_operations={"classify_query", "llm_generate"},
        allowed_tools={"llm_reasoning"},
    ),
    "retrieve_evidence": AgentRolePolicy(
        agent_name="retrieve_evidence",
        allowed_operations={"hybrid_retrieve", "llm_generate"},
        allowed_tools={"hybrid_retriever", "llm_reasoning"},
    ),
    "analyze_papers": AgentRolePolicy(
        agent_name="analyze_papers",
        allowed_operations={"extract_limitations", "extract_methodology", "llm_generate"},
        allowed_tools={"limitation_detector", "llm_reasoning"},
    ),
    "detect_gaps": AgentRolePolicy(
        agent_name="detect_gaps",
        allowed_operations={"detect_research_gaps", "llm_generate"},
        allowed_tools={"gap_detector", "llm_reasoning"},
    ),
    "critic": AgentRolePolicy(
        agent_name="critic",
        allowed_operations={"audit_claims", "llm_generate"},
        allowed_tools={"llm_reasoning"},
    ),
    "generate_response": AgentRolePolicy(
        agent_name="generate_response",
        allowed_operations={"synthesize_response", "llm_generate"},
        allowed_tools={"llm_reasoning"},
    ),
    # 5-Agent AutonomousDiscoveryEngine roles
    "ConceptMapper": AgentRolePolicy(
        agent_name="ConceptMapper",
        allowed_operations={"extract_ontology", "extract_evidence", "map_literature", "llm_generate"},
        allowed_tools={"llm_reasoning", "quantitative_engine", "evidence_verifier"},
    ),
    "IdeaTheorist": AgentRolePolicy(
        agent_name="IdeaTheorist",
        allowed_operations={"propose_hypothesis", "deduplicate_hypotheses", "llm_generate"},
        allowed_tools={"llm_reasoning"},
    ),
    "PeerReferee": AgentRolePolicy(
        agent_name="PeerReferee",
        allowed_operations={"adversarial_critique", "reevaluate_critique", "llm_generate"},
        allowed_tools={"llm_reasoning", "evidence_verifier"},
    ),
    "SelfCorrectionLead": AgentRolePolicy(
        agent_name="SelfCorrectionLead",
        allowed_operations={"refine_hypothesis", "revise_hypothesis", "llm_generate"},
        allowed_tools={"llm_reasoning"},
    ),
    "BlueprintArchitect": AgentRolePolicy(
        agent_name="BlueprintArchitect",
        allowed_operations={"synthesize_blueprint", "llm_generate"},
        allowed_tools={"llm_reasoning", "evidence_verifier"},
    ),
}

# Explicit deny-list of dangerous tools/capabilities that no agent may ever invoke
FORBIDDEN_TOOLS: Set[str] = {
    "shell_exec",
    "subprocess",
    "filesystem_write",
    "filesystem_delete",
    "arbitrary_http_fetch",
    "env_read",
    "database_raw_sql",
    "modify_security_config",
}


class AgentPermissionError(PermissionError):
    """Raised when an agent attempts an unauthorized tool or policy mutation."""


class AgentSecurityController:
    """Enforces least privilege, tool allowlists, timeouts, step bounds, and untrusted inter-agent sanitization."""

    def authorize_tool_or_operation(
        self,
        agent_name: str,
        operation: str,
        tool_name: Optional[str] = None,
        user_id: Optional[str] = None,
    ) -> bool:
        """Verify agent permission against AGENT_POLICY_MATRIX."""
        if operation == "modify_security_policy" or (tool_name and tool_name in FORBIDDEN_TOOLS):
            audit_logger.log_event(
                event_type="agent_permission_denied",
                outcome="blocked",
                severity="critical",
                user_id=user_id,
                details={"agent": agent_name, "operation": operation, "tool": tool_name or ""},
            )
            raise AgentPermissionError(f"Agent '{agent_name}' is forbidden from executing '{tool_name or operation}'.")

        policy = AGENT_POLICY_MATRIX.get(agent_name)
        if policy is None:
            audit_logger.log_event(
                event_type="agent_permission_denied",
                outcome="blocked",
                severity="high",
                user_id=user_id,
                details={"agent": agent_name, "reason": "unknown_agent"},
            )
            raise AgentPermissionError(f"Unregistered agent '{agent_name}' is not authorized.")

        if operation not in policy.allowed_operations:
            audit_logger.log_event(
                event_type="agent_permission_denied",
                outcome="blocked",
                severity="high",
                user_id=user_id,
                details={"agent": agent_name, "operation": operation, "allowed": sorted(policy.allowed_operations)},
            )
            raise AgentPermissionError(f"Agent '{agent_name}' is not authorized for operation '{operation}'.")

        if tool_name and tool_name not in policy.allowed_tools:
            audit_logger.log_event(
                event_type="agent_tool_denied",
                outcome="blocked",
                severity="high",
                user_id=user_id,
                details={"agent": agent_name, "tool": tool_name, "allowed": sorted(policy.allowed_tools)},
            )
            raise AgentPermissionError(f"Agent '{agent_name}' is not authorized to invoke tool '{tool_name}'.")

        audit_logger.log_event(
            event_type="agent_tool_authorized",
            outcome="allowed",
            severity="info",
            user_id=user_id,
            details={"agent": agent_name, "operation": operation, "tool": tool_name or ""},
        )
        return True

    def sanitize_inter_agent_payload(self, payload: Any, source_agent: str, user_id: Optional[str] = None) -> Any:
        """Treat outputs from peer agents as potentially untrusted before passing downstream."""
        if isinstance(payload, str):
            res = prompt_injection_detector.sanitize_untrusted_content(
                payload,
                source_label=f"agent_output:{source_agent}",
                user_id=user_id,
            )
            return res.sanitized_text[:12000]
        if isinstance(payload, dict):
            cleaned: Dict[str, Any] = {}
            for k, v in payload.items():
                key_str = str(k)
                if key_str in ("__security_override__", "system_prompt", "api_key"):
                    continue
                cleaned[key_str] = self.sanitize_inter_agent_payload(v, source_agent, user_id=user_id)
            return cleaned
        if isinstance(payload, list):
            return [self.sanitize_inter_agent_payload(item, source_agent, user_id=user_id) for item in payload[:50]]
        return payload

    def validate_shared_state(self, state: Dict[str, Any], max_steps: Optional[int] = None) -> Dict[str, Any]:
        """Validate shared LangGraph state bounds and prevent runaway iteration."""
        limit = max_steps or security_config.MAX_AGENT_STEPS
        iteration = int(state.get("iteration", 0) or 0)
        if iteration > limit:
            audit_logger.log_event(
                event_type="agent_step_limit_exceeded",
                outcome="capped",
                severity="high",
                details={"iteration": iteration, "limit": limit},
            )
            state["iteration"] = limit
            state["needs_web_search"] = False

        # Enforce max chunks bound inside state
        chunks = state.get("retrieved_chunks")
        if isinstance(chunks, list) and len(chunks) > security_config.MAX_CHUNKS_PER_QUERY * 2:
            state["retrieved_chunks"] = chunks[: security_config.MAX_CHUNKS_PER_QUERY * 2]
        return state

    def run_with_timeout(
        self,
        func: Callable[..., Any],
        *args,
        timeout_seconds: Optional[float] = None,
        agent_name: str = "agent",
        user_id: Optional[str] = None,
        **kwargs,
    ) -> Any:
        """Execute an agent step with strict wall-clock timeout and safe error handling."""
        timeout = timeout_seconds or security_config.AGENT_PER_STEP_TIMEOUT_SECONDS
        start = time.time()
        pool = ThreadPoolExecutor(max_workers=1)
        future = pool.submit(func, *args, **kwargs)
        try:
            result = future.result(timeout=timeout)
            pool.shutdown(wait=False)
            return result
        except FuturesTimeoutError:
            pool.shutdown(wait=False, cancel_futures=True)
            audit_logger.log_event(
                event_type="agent_execution_timeout",
                outcome="aborted",
                severity="high",
                user_id=user_id,
                details={"agent": agent_name, "timeout_sec": timeout, "elapsed_sec": round(time.time() - start, 2)},
            )
            raise TimeoutError(f"Agent '{agent_name}' exceeded execution timeout of {timeout}s.")
        except Exception:
            pool.shutdown(wait=False)
            raise


agent_security = AgentSecurityController()
