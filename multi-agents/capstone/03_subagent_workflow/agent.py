from __future__ import annotations

from capstone.common.config import CapstoneConfig, build_llm, logger

# TODO: align exact class/factory names with src/framework/
from framework.agent.builder import AgentBuilder
from framework.skills.discovery import discover_skills
from framework.subagent.spec import SubAgentSpec
from framework.subagent.tools import build_subagent_tools
from framework.tools.default.interpreter import InterpreterTool
from framework.tools.default.read_file import ReadFileTool

# Expected/drafted signatures (replace with actual from src/framework/):
# class SubAgentSpec:
#     def __init__(
#         self,
#         name: str,
#         description: str,
#         agent: LLMAgent,
#         **kwargs,
#     ): ...
#
# def build_subagent_tools(specs: list[SubAgentSpec]) -> list[BaseTool]: ...
#
# def discover_skills(path: str | Path | None = None) -> list[BaseTool]: ...

PLANNER_PROMPT = """You are a Planning Sub-Agent.
Break the user's goal into a clear, ordered list of small, verifiable steps.
Do not write full code—focus on architecture, edge cases, and acceptance criteria.
"""

CODER_PROMPT = """You are a Coding Sub-Agent.
Implement the requested step cleanly using the interpreter and file-reading tools.
Verify your code runs without errors and return the concise result.
"""

REVIEWER_PROMPT = """You are a Review Sub-Agent.
Inspect the proposed plan or code for correctness, edge cases, and adherence to requirements.
Use any discovered review skills when available. Provide actionable, concise feedback.
"""

COORDINATOR_PROMPT = """You are a Hierarchical Coordinator Agent.
Delegate specialized work to your sub-agents:
- Use the `planner` sub-agent first to decompose complex requests.
- Use the `coder` sub-agent to implement and verify individual steps.
- Use the `reviewer` sub-agent to validate outputs before responding.
Synthesize the final answer clearly for the user.
"""


def _build_subagents(cfg: CapstoneConfig, llm):
    """Instantiate the local planner, coder, and reviewer sub-agents."""
    # TODO: verify builder methods in src/framework/agent/builder.py
    planner_agent = (
        AgentBuilder()
        .with_name("planner")
        .with_llm(llm)
        .with_system_prompt(PLANNER_PROMPT)
        .build()
    )

    # TODO: verify tool constructors in src/framework/tools/default/
    coder_agent = (
        AgentBuilder()
        .with_name("coder")
        .with_llm(llm)
        .with_system_prompt(CODER_PROMPT)
        .with_tools([ReadFileTool(), InterpreterTool()])
        .build()
    )

    # TODO: verify skill discovery API in src/framework/skills/discovery.py
    review_skills = discover_skills()
    reviewer_agent = (
        AgentBuilder()
        .with_name("reviewer")
        .with_llm(llm)
        .with_system_prompt(REVIEWER_PROMPT)
        .with_tools(review_skills)
        .build()
    )

    # TODO: verify SubAgentSpec fields in src/framework/subagent/spec.py
    return [
        SubAgentSpec(
            name="planner",
            description="Decomposes a goal into concrete, ordered steps and acceptance criteria.",
            agent=planner_agent,
        ),
        SubAgentSpec(
            name="coder",
            description="Writes, reads files, and executes Python code to implement a step.",
            agent=coder_agent,
        ),
        SubAgentSpec(
            name="reviewer",
            description="Reviews plans or code for bugs, edge cases, and quality.",
            agent=reviewer_agent,
        ),
    ]


def create_subagent_coordinator(config: CapstoneConfig | None = None):
    """Build and return the top-level coordinator agent with local sub-agent tools."""
    cfg = config or CapstoneConfig()
    llm = build_llm(cfg)

    logger.info("Building sub-agent specs (planner, coder, reviewer)")
    specs = _build_subagents(cfg, llm)

    # TODO: verify sub-agent tool adapter in src/framework/subagent/tools.py
    subagent_tools = build_subagent_tools(specs)

    logger.info("Building Coordinator Agent with model=%s", cfg.model_name)
    # TODO: verify builder methods in src/framework/agent/builder.py
    coordinator = (
        AgentBuilder()
        .with_name("subagent_coordinator")
        .with_llm(llm)
        .with_system_prompt(COORDINATOR_PROMPT)
        .with_tools(subagent_tools)
        .build()
    )
    return coordinator