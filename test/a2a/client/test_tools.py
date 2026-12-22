"""Tests for framework.a2a.client.tools."""

import json
from types import SimpleNamespace

import pytest

from framework.a2a.client.spec import A2AAgentSpec
from framework.a2a.client.tools import UseA2AAgentTool
from framework.data_structures import ToolCall


def _make_spec(name: str) -> A2AAgentSpec:
    card = SimpleNamespace(
        name=name,
        description=f"{name} desc",
        supported_interfaces=[SimpleNamespace(url=f"http://{name}/rpc")],
        skills=[],
    )
    return A2AAgentSpec.from_agent_card(card)  # type: ignore[arg-type]


class TestUseA2AAgentTool:
    def test_metadata_and_schema_enum(self) -> None:
        tool = UseA2AAgentTool({"beta": _make_spec("beta"), "alpha": _make_spec("alpha")})
        assert tool.name == "from_scratch__use_a2a_agent"
        props = tool.parameters_json_schema["properties"]
        assert props["name"]["enum"] == ["alpha", "beta"]
        assert "task_id" in props
        assert tool.parameters_json_schema["required"] == ["name", "task"]

    def test_schema_omits_enum_when_empty(self) -> None:
        tool = UseA2AAgentTool({})
        assert "enum" not in tool.parameters_json_schema["properties"]["name"]

    @pytest.mark.asyncio
    async def test_valid_call_returns_simulated_response(self) -> None:
        tool = UseA2AAgentTool({"peer": _make_spec("peer")})
        tc = ToolCall(
            id="c1",
            tool_name=tool.name,
            arguments={"name": "peer", "task": "Check status"},
        )
        res = await tool(tc)
        assert res.tool_call_id == "c1"
        assert res.error is None
        assert "peer" in str(res.content)
        assert "Check status" in str(res.content)

    @pytest.mark.asyncio
    async def test_invalid_arguments_return_validation_error(self) -> None:
        tool = UseA2AAgentTool({"peer": _make_spec("peer")})
        tc = ToolCall(
            id="c2",
            tool_name=tool.name,
            arguments={"name": "unknown", "task": "Check status"},
        )
        res = await tool(tc)
        assert res.tool_call_id == "c2"
        assert res.error == "Validation failed"
        payload = json.loads(str(res.content))
        assert payload["error_type"] == "ValidationError"