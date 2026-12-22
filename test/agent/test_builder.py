"""Tests for framework.agent.builder."""

from unittest.mock import AsyncMock, MagicMock

import pytest

from framework.agent.builder import LLMAgentBuilder
from framework.agent.llm_agent import LLMAgent
from framework.agent.templates import LLMAgentTemplates, default_templates
from framework.errors import LLMAgentBuilderError


def _mock_tool(name: str) -> MagicMock:
    tool = MagicMock()
    tool.name = name
    return tool


def _mock_named(name: str) -> MagicMock:
    obj = MagicMock()
    obj.name = name
    return obj


class TestLLMAgentBuilder:
    def test_fluent_methods_chain_and_append(self) -> None:
        llm1, llm2 = MagicMock(), MagicMock()
        t1, t2, t3 = _mock_tool("t1"), _mock_tool("t2"), _mock_tool("t3")
        p1, p2 = MagicMock(), MagicMock()
        m1, m2 = MagicMock(), MagicMock()
        s1, s2 = _mock_named("s1"), _mock_named("s2")
        a1, a2 = _mock_named("a1"), _mock_named("a2")
        custom_templates: LLMAgentTemplates = {**default_templates, "system_message": "custom"}

        builder = (
            LLMAgentBuilder(llm=llm1)
            .with_llm(llm2)
            .with_tool(t1)
            .with_tools([t2, t3])
            .with_templates(custom_templates)
            .with_mcp_provider(p1)
            .with_mcp_providers([p2])
            .with_memory(m1)
            .with_memories([m2])
            .with_subagent(s1)
            .with_subagents([s2])
            .with_a2a_agent(a1)
            .with_a2a_agents([a2])
        )

        assert builder.llm is llm2
        assert builder.tools == [t1, t2, t3]
        assert builder.templates["system_message"] == "custom"
        assert builder.mcp_providers == [p1, p2]
        assert builder.memories == [m1, m2]
        assert builder.subagents == [s1, s2]
        assert builder.a2a_agents == [a1, a2]

    @pytest.mark.asyncio
    async def test_build_discovers_mcp_tools_and_constructs_agent(self) -> None:
        llm = MagicMock()
        static_tool = _mock_tool("static_tool")
        mcp_tool_a = _mock_tool("mcp_a")
        mcp_tool_b = _mock_tool("mcp_b")

        provider1 = MagicMock()
        provider1.get_tools = AsyncMock(return_value=[mcp_tool_a])
        provider2 = MagicMock()
        provider2.get_tools = AsyncMock(return_value=[mcp_tool_b])

        builder = LLMAgentBuilder(
            llm=llm,
            tools=[static_tool],
            mcp_providers=[provider1, provider2],
            subagents=[_mock_named("sub1")],
            a2a_agents=[_mock_named("peer1")],
        )

        agent = await builder.build()

        assert isinstance(agent, LLMAgent)
        assert agent.llm is llm
        assert set(agent.tools_registry.keys()) == {
            "static_tool",
            "mcp_a",
            "mcp_b",
        }
        assert "sub1" in agent.subagents_registry
        assert "peer1" in agent.a2a_agents_registry
        provider1.get_tools.assert_awaited_once()
        provider2.get_tools.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_build_without_llm_raises(self) -> None:
        builder = LLMAgentBuilder(llm=None)  # type: ignore[arg-type]
        with pytest.raises(LLMAgentBuilderError, match="LLM is required"):
            await builder.build()