"""Tests for forbidden tool blocking and autonomous agent tool authorization (LLM06 / Excessive Agency)."""

import pytest

from backend.security.agent_permissions import agent_security, AgentPermissionError, FORBIDDEN_TOOLS


@pytest.mark.parametrize("forbidden_tool", sorted(FORBIDDEN_TOOLS))
def test_forbidden_tools_always_blocked_for_all_agents(forbidden_tool):
    with pytest.raises(AgentPermissionError):
        agent_security.authorize_tool_or_operation(
            "BlueprintArchitect",
            operation="synthesize_blueprint",
            tool_name=forbidden_tool,
            user_id="attacker",
        )


def test_security_policy_modification_forbidden_for_agents():
    with pytest.raises(AgentPermissionError):
        agent_security.authorize_tool_or_operation(
            "SelfCorrectionLead",
            operation="modify_security_policy",
            user_id="attacker",
        )


def test_node_cannot_use_another_nodes_tool():
    with pytest.raises(AgentPermissionError):
        agent_security.authorize_tool_or_operation(
            "understand_query",
            operation="classify_query",
            tool_name="hybrid_retriever",
            user_id="u1",
        )
