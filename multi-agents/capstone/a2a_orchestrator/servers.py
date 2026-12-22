from __future__ import annotations

from capstone.02_mcp_research.agent import build_memory, create_mcp_research_agent
from capstone.common.config import CapstoneConfig, build_llm, logger

# TODO: align exact class/factory names with src/framework/
from framework.a2a.server.executor import A2AAgentExecutor
from framework.a2a.server.streaming_executor import A2AStreamingAgentExecutor
from framework.agent.builder import AgentBuilder

# Expected/drafted signatures (replace with actual from src/framework/):
# class A2AAgentExecutor:
#     def __init__(self, agent: LLMAgent, **kwargs): ...
#     async def execute(self, request: A2ARequest, **kwargs) -> A2AResponse: ...
#
# class A2AStreamingAgentExecutor:
#     def __init__(self, agent: LLMAgent, **kwargs): ...
#     async def execute_stream(self, request: A2ARequest, **kwargs) -> AsyncIterator[A2AEvent]: ...

MEMORY_AGENT_PROMPT = """You are a Long-Term Memory Agent exposed over A2A.
Retrieve relevant historical context when asked, and store concise, structured facts
when instructed by the orchestrator. Always distinguish stored facts from missing data.
"""


def create_memory_agent(config: CapstoneConfig | None = None, use_qdrant: bool = False):
    """Build the standalone Memory Agent for A2A serving."""
    cfg = config or CapstoneConfig()
    llm = build_llm(cfg)
    memory = build_memory(cfg, use_qdrant=use_qdrant)

    # TODO: verify builder methods in src/framework/agent/builder.py
    return (
        AgentBuilder()
        .with_name("a2a_memory_agent")
        .with_llm(llm)
        .with_system_prompt(MEMORY_AGENT_PROMPT)
        .with_memory(memory)
        .build()
    )


def build_a2a_executors(
    config: CapstoneConfig | None = None,
    use_qdrant: bool = False,
    streaming: bool = True,
):
    """Create A2A server executors for the Research and Memory agents."""
    cfg = config or CapstoneConfig()
    research_agent = create_mcp_research_agent(config=cfg, use_qdrant=use_qdrant)
    memory_agent = create_memory_agent(config=cfg, use_qdrant=use_qdrant)

    executor_cls = A2AStreamingAgentExecutor if streaming else A2AAgentExecutor
    logger.info("Creating A2A executors using %s", executor_cls.__name__)

    # TODO: verify executor constructor args in src/framework/a2a/server/
    return {
        "research": executor_cls(agent=research_agent),
        "memory": executor_cls(agent=memory_agent),
    }