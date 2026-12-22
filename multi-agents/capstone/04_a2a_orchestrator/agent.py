from __future__ import annotations

import os

from capstone.common.config import CapstoneConfig, build_llm, logger

# TODO: align exact class/factory names with src/framework/
from framework.a2a.client.spec import A2AAgentSpec
from framework.a2a.client.tools import build_a2a_tools
from framework.agent.builder import AgentBuilder

# Expected/drafted signatures (replace with actual from src/framework/):
# class A2AAgentSpec:
#     def __init__(
#         self,
#         name: str,
#         url: str,
#         description: str,
#         streaming: bool = True,
#         **kwargs,
#     ): ...
#
# def build_a2a_tools(specs: list[A2AAgentSpec]) -> list[BaseTool]: ...

ORCHESTRATOR_PROMPT = """You are a Distributed A2A Orchestrator Agent.
You coordinate two remote specialist agents:
- `research_agent`: Queries external MCP tools and gathers up-to-date information.
- `memory_agent`: Retrieves prior findings and persists new takeaways across sessions.

Workflow:
1. Query `memory_agent` first to see what is already known.
2. Call `research_agent` to fill in gaps or gather fresh evidence.
3. Send concise, structured takeaways back to `memory_agent` for storage.
4. Synthesize a clear final answer for the user.
"""


def create_a2a_orchestrator(
    config: CapstoneConfig | None = None,
    research_agent_url: str | None = None,
    memory_agent_url: str | None = None,
    streaming: bool = True,
):
    """Build and return the client-side A2A Manager/Orchestrator agent."""
    cfg = config or CapstoneConfig()
    llm = build_llm(cfg)

    research_url = research_agent_url or os.getenv("A2A_RESEARCH_URL", "http://localhost:8001")
    memory_url = memory_agent_url or os.getenv("A2A_MEMORY_URL", "http://localhost:8002")

    # TODO: verify A2AAgentSpec fields in src/framework/a2a/client/spec.py
    specs = [
        A2AAgentSpec(
            name="research_agent",
            url=research_url,
            description="Remote MCP-backed agent for live research and external tool calls.",
            streaming=streaming,
        ),
        A2AAgentSpec(
            name="memory_agent",
            url=memory_url,
            description="Remote long-term memory agent for recalling and storing session findings.",
            streaming=streaming,
        ),
    ]

    logger.info(
        "Connecting A2A client tools to research=%s, memory=%s",
        research_url,
        memory_url,
    )
    # TODO: verify tool adapter function in src/framework/a2a/client/tools.py
    a2a_tools = build_a2a_tools(specs)

    # TODO: verify builder methods in src/framework/agent/builder.py
    orchestrator = (
        AgentBuilder()
        .with_name("a2a_orchestrator")
        .with_llm(llm)
        .with_system_prompt(ORCHESTRATOR_PROMPT)
        .with_tools(a2a_tools)
        .build()
    )
    return orchestrator