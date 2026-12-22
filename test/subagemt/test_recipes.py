"""Tests for framework.subagents.recipes."""

from unittest.mock import MagicMock

from framework.subagents.constants import (
    EXPLORE_MAX_STEPS,
    EXPLORE_NAME,
    GENERAL_MAX_STEPS,
    GENERAL_NAME,
)
from framework.subagents.recipes import explore_subagent, general_subagent
from framework.tools.default import DEFAULT_TOOLS, ReadFileTool


class TestSubAgentRecipes:
    def test_general_subagent_defaults(self) -> None:
        llm = MagicMock()
        spec = general_subagent(llm=llm)

        assert spec.name == GENERAL_NAME
        assert spec.max_steps == GENERAL_MAX_STEPS
        assert spec.builder.llm is llm
        assert len(spec.builder.tools) == len(DEFAULT_TOOLS)

    def test_general_subagent_custom_overrides(self) -> None:
        llm = MagicMock()
        memories = [MagicMock()]
        spec = general_subagent(
            llm=llm,
            name="custom-general",
            max_steps=5,
            memories=memories,
        )
        assert spec.name == "custom-general"
        assert spec.max_steps == 5
        assert spec.builder.memories == memories

    def test_explore_subagent_defaults(self) -> None:
        llm = MagicMock()
        spec = explore_subagent(llm=llm)

        assert spec.name == EXPLORE_NAME
        assert spec.max_steps == EXPLORE_MAX_STEPS
        assert spec.builder.llm is llm
        assert len(spec.builder.tools) == 1
        assert isinstance(spec.builder.tools[0], ReadFileTool)