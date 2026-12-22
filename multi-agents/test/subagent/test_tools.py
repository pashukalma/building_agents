"""Tests for framework.subagents.tools."""

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from framework.data_structures import ToolCall
from framework.data_structures.skill import SkillScope
from framework.logger import current_subagent_name
from framework.subagents.spec import SubAgentSpec
from framework.subagents.tools import UseSubAgentTool


def _make_spec(
    name: str,
    result_content: str = "subagent done",
    side_effect: Exception | None = None,
) -> tuple[SubAgentSpec, AsyncMock, AsyncMock]:
    agent = AsyncMock()
    if side_effect is not None:
        agent.run.side_effect = side_effect
    else:
        agent.run.return_value = SimpleNamespace(content=result_content)

    builder = MagicMock()
    builder.build = AsyncMock(return_value=agent)

    spec = SubAgentSpec(
        name=name,
        description=f"{name} description",
        builder=builder,
        max_steps=7,
        skills_scopes=[SkillScope.PROJECT],
        explicit_only_skills={"internal"},
    )
    return spec, builder.build, agent.run


class TestUseSubAgentTool:
    def test_metadata_and_schema_enum(self) -> None:
        spec_b, _, _ = _make_spec("beta")
        spec_a, _, _ = _make_spec("alpha")
        tool = UseSubAgentTool({"beta": spec_b, "alpha": spec_a})

        assert tool.name == "from_scratch__use_subagent"
        assert tool.parameters_json_schema["properties"]["name"]["enum"] == [
            "alpha",
            "beta",
        ]
        assert tool.parameters_json_schema["required"] == ["name", "task"]

    def test_schema_omits_enum_when_registry_empty(self) -> None:
        tool = UseSubAgentTool({})
        assert "enum" not in tool.parameters_json_schema["properties"]["name"]

    @pytest.mark.asyncio
    async def test_dispatches_task_and_resets_context_var(self) -> None:
        spec, build_mock, run_mock = _make_spec("helper", result_content="All set")
        seen_subagent_names: list[str | None] = []

        async def _capture_run(*args, **kwargs):
            seen_subagent_names.append(current_subagent_name.get())
            return SimpleNamespace(content="All set")

        run_mock.side_effect = _capture_run
        tool = UseSubAgentTool({"helper": spec})
        tc = ToolCall(
            tool_name=tool.name,
            arguments={"name": "helper", "task": "Analyze logs"},
        )

        res = await tool(tc)

        assert not res.error
        assert res.content == "All set"
        build_mock.assert_awaited_once()
        assert seen_subagent_names == ["helper"]
        assert current_subagent_name.get() is None

        _, call_kwargs = run_mock.call_args
        assert call_kwargs["max_steps"] == 7
        assert call_kwargs["skills_scopes"] == [SkillScope.PROJECT]
        assert call_kwargs["explicit_only_skills"] == {"internal"}

    @pytest.mark.asyncio
    async def test_invalid_arguments_return_validation_error(self) -> None:
        spec, build_mock, _ = _make_spec("helper")
        tool = UseSubAgentTool({"helper": spec})
        tc = ToolCall(
            tool_name=tool.name,
            arguments={"name": "unknown", "task": "Do work"},
        )

        res = await tool(tc)

        assert res.error
        assert build_mock.await_count == 0
        payload = json.loads(res.content)
        assert isinstance(payload, dict)

    @pytest.mark.asyncio
    async def test_subagent_exception_returns_error_and_resets_context_var(
        self,
    ) -> None:
        spec, _, _ = _make_spec("boom", side_effect=RuntimeError("failed hard"))
        tool = UseSubAgentTool({"boom": spec})
        tc = ToolCall(
            tool_name=tool.name,
            arguments={"name": "boom", "task": "Trigger error"},
        )

        res = await tool(tc)

        assert res.error
        payload = json.loads(res.content)
        assert payload["error_type"] == "RuntimeError"
        assert payload["subagent"] == "boom"
        assert payload["message"] == "failed hard"
        assert current_subagent_name.get() is None