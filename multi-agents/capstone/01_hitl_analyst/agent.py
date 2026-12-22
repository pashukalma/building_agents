from __future__ import annotations

from capstone.common.config import CapstoneConfig, build_llm, logger

# TODO: align exact class/factory names with src/framework/
# Expected/drafted signatures:
# class AgentBuilder:
#     def with_name(self, name: str) -> "AgentBuilder": ...
#     def with_llm(self, llm: BaseLLM) -> "AgentBuilder": ...
#     def with_system_prompt(self, prompt: str) -> "AgentBuilder": ...
#     def with_tools(self, tools: list[BaseTool]) -> "AgentBuilder": ...
#     def with_memory(self, memory: Memory) -> "AgentBuilder": ...
#     def build(self) -> LLMAgent: ...
#
# class ReadFileTool(BaseTool):
#     def __init__(self, allowed_dirs: list[str] | None = None): ...
#
# class InterpreterTool(BaseTool):
#     def __init__(self, timeout: int = 30): ...
#
# class HumanInputTool(BaseTool):
#     def __init__(self, prompt_fn: Callable[[str], str] | None = None): ...

from framework.agent.builder import AgentBuilder
from framework.tools.default.human_input import HumanInputTool
from framework.tools.default.interpreter import InterpreterTool
from framework.tools.default.read_file import ReadFileTool

SYSTEM_PROMPT = """You are a careful Data Analyst Agent.
Follow this workflow strictly:
1. Use the file-reading tool to inspect the dataset schema and a small sample of rows.
2. Propose a concise analysis and cleaning plan.
3. ALWAYS use the human input tool to get explicit approval before executing code that modifies files, drops rows, or runs heavy computations.
4. Once approved, run the analysis with the interpreter tool and summarize key findings clearly.
"""


def create_hitl_analyst(config: CapstoneConfig | None = None):
    """Build and return the Human-in-the-Loop Data Analyst agent."""
    cfg = config or CapstoneConfig()
    llm = build_llm(cfg)

    tools = [
        ReadFileTool(),
        InterpreterTool(),
        HumanInputTool(),
    ]

    logger.info("Building HITL Data Analyst with model=%s", cfg.model_name)

    # TODO: adjust builder method chain to match src/framework/agent/builder.py
    agent = (
        AgentBuilder()
        .with_name("hitl_data_analyst")
        .with_llm(llm)
        .with_system_prompt(SYSTEM_PROMPT)
        .with_tools(tools)
        .build()
    )
    return agent