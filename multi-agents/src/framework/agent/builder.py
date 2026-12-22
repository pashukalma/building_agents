"""LLM Agent Builder."""

import asyncio
from itertools import chain
from typing import TYPE_CHECKING

from typing_extensions import Self

from framework.a2a.client.spec import A2AAgentSpec
from framework.agent.templates import LLMAgentTemplates, default_templates
from framework.base import LLM
from framework.base.tool import Tool
from framework.errors import LLMAgentBuilderError
from framework.memory.memory import Memory
from framework.tools.mcp import MCPToolProvider

from .llm_agent import LLMAgent

if TYPE_CHECKING:
    from framework.subagents.spec import SubAgentSpec


class LLMAgentBuilder:
    """Builder for LLM Agents."""

    def __init__(  # noqa: PLR0913
        self,
        llm: LLM,
        tools: list[Tool] | None = None,
        templates: LLMAgentTemplates = default_templates,
        mcp_providers: list[MCPToolProvider] | None = None,
        memories: list[Memory] | None = None,
        subagents: list["SubAgentSpec"] | None = None,
        a2a_agents: list[A2AAgentSpec] | None = None,
    ) -> None:
        """Initialize an LLMAgentBuilder."""
        self.llm = llm
        self.tools: list[Tool] = list(tools) if tools else []
        self.templates = templates
        self.mcp_providers: list[MCPToolProvider] = (
            list(mcp_providers) if mcp_providers else []
        )
        self.memories: list[Memory] = list(memories) if memories else []
        self.subagents: list[SubAgentSpec] = list(subagents) if subagents else []
        self.a2a_agents: list[A2AAgentSpec] = (
            list(a2a_agents) if a2a_agents else []
        )

    def with_llm(self, llm: LLM) -> Self:
        self.llm = llm
        return self

    def with_tool(self, tool: Tool) -> Self:
        self.tools.append(tool)
        return self

    def with_tools(self, tools: list[Tool]) -> Self:
        self.tools.extend(tools)
        return self

    def with_templates(self, templates: LLMAgentTemplates) -> Self:
        self.templates = templates
        return self

    def with_mcp_provider(self, mcp_provider: MCPToolProvider) -> Self:
        self.mcp_providers.append(mcp_provider)
        return self

    def with_mcp_providers(self, mcp_providers: list[MCPToolProvider]) -> Self:
        self.mcp_providers.extend(mcp_providers)
        return self

    def with_memory(self, memory: Memory) -> Self:
        self.memories.append(memory)
        return self

    def with_memories(self, memories: list[Memory]) -> Self:
        self.memories.extend(memories)
        return self

    def with_subagent(self, subagent: "SubAgentSpec") -> Self:
        self.subagents.append(subagent)
        return self

    def with_subagents(self, subagents: list["SubAgentSpec"]) -> Self:
        self.subagents.extend(subagents)
        return self

    def with_a2a_agent(self, a2a_agent: A2AAgentSpec) -> Self:
        self.a2a_agents.append(a2a_agent)
        return self

    def with_a2a_agents(self, a2a_agents: list[A2AAgentSpec]) -> Self:
        self.a2a_agents.extend(a2a_agents)
        return self

    async def build(self) -> LLMAgent:
        if not self.llm:
            raise LLMAgentBuilderError("LLM is required")

        discovered_tools = list(
            chain.from_iterable(
                await asyncio.gather(
                    *(provider.get_tools() for provider in self.mcp_providers),
                ),
            ),
        )

        return LLMAgent(
            llm=self.llm,
            tools=self.tools + discovered_tools,
            templates=self.templates,
            memories=self.memories,
            subagents=self.subagents,
            a2a_agents=self.a2a_agents,
        )