"""Standard subagent recipes for common default rosters."""

from framework.agent import LLMAgentBuilder
from framework.base.llm import LLM
from framework.memory.memory import Memory
from framework.tools.default import DEFAULT_TOOLS, ReadFileTool

from .constants import (
    EXPLORE_MAX_STEPS,
    EXPLORE_NAME,
    GENERAL_MAX_STEPS,
    GENERAL_NAME,
)
from .spec import SubAgentSpec


def general_subagent(
    llm: LLM,
    name: str = GENERAL_NAME,
    max_steps: int = GENERAL_MAX_STEPS,
    memories: list[Memory] | None = None,
) -> SubAgentSpec:
    """Return a general-purpose subagent spec."""
    return SubAgentSpec(
        name=name,
        description=(
            "General-purpose subagent for open-ended research, "
            "multi-step tasks, or work that benefits from an isolated "
            "context. Equipped with file reading and Python execution."
        ),
        builder=LLMAgentBuilder(
            llm=llm,
            tools=list(DEFAULT_TOOLS),
            memories=memories,
        ),
        max_steps=max_steps,
    )


def explore_subagent(
    llm: LLM,
    name: str = EXPLORE_NAME,
    max_steps: int = EXPLORE_MAX_STEPS,
    memories: list[Memory] | None = None,
) -> SubAgentSpec:
    """Return a read-only, lookup-tuned subagent spec."""
    return SubAgentSpec(
        name=name,
        description=(
            "Read-only subagent for quickly finding and reading files. "
            "Use for lookups and fact-finding, not multi-step work."
        ),
        builder=LLMAgentBuilder(
            llm=llm,
            tools=[ReadFileTool()],
            memories=memories,
        ),
        max_steps=max_steps,
    )