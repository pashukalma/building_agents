"""Tests for framework.tools.default.human_input."""

import json
from unittest.mock import patch

import pytest

from framework.data_structures import ToolCall
from framework.tools.default.human_input import (
    HumanInputTool,
    SharedConsoleHumanInputTool,
)


class TestHumanInputTool:
    def test_metadata_and_schema(self) -> None:
        tool = HumanInputTool()
        assert tool.name == "from_scratch__human_input"
        assert tool.parameters_json_schema["required"] == ["prompt"]
        assert "choices" in tool.parameters_json_schema["properties"]

    def test_returns_operator_response(self) -> None:
        tool = HumanInputTool()
        tc = ToolCall(
            tool_name=tool.name,
            arguments={"prompt": "Continue?", "choices": ["y", "n"]},
        )
        with patch(
            "framework.tools.default.human_input._prompt_human",
            return_value="y",
        ) as mock_prompt:
            res = tool(tc)

        mock_prompt.assert_called_once_with("Continue?", ["y", "n"])
        assert not res.error
        assert res.content == "y"

    def test_validation_error_on_empty_prompt(self) -> None:
        tool = HumanInputTool()
        tc = ToolCall(tool_name=tool.name, arguments={"prompt": ""})
        res = tool(tc)
        assert res.error
        assert json.loads(res.content)["error_type"] == "ValidationError"

    def test_handles_eof_and_keyboard_interrupt(self) -> None:
        tool = HumanInputTool()
        tc = ToolCall(tool_name=tool.name, arguments={"prompt": "Name?"})

        with patch(
            "framework.tools.default.human_input._prompt_human",
            side_effect=EOFError,
        ):
            res_eof = tool(tc)
        assert res_eof.error
        assert "EOF" in res_eof.content or "stdin closed" in res_eof.content

        with patch(
            "framework.tools.default.human_input._prompt_human",
            side_effect=KeyboardInterrupt,
        ):
            res_int = tool(tc)
        assert res_int.error
        assert "KeyboardInterrupt" in res_int.content


class TestSharedConsoleHumanInputTool:
    @pytest.mark.asyncio
    async def test_passes_agent_name_and_returns_response(self) -> None:
        tool = SharedConsoleHumanInputTool(agent_name="planner")
        assert tool.name == "from_scratch__human_input"
        tc = ToolCall(
            tool_name=tool.name,
            arguments={"prompt": "Approve?"},
        )
        with patch(
            "framework.tools.default.human_input._prompt_human",
            return_value="yes",
        ) as mock_prompt:
            res = await tool(tc)

        mock_prompt.assert_called_once_with("Approve?", None, "planner")
        assert not res.error
        assert res.content == "yes"

    @pytest.mark.asyncio
    async def test_validation_error_on_missing_prompt(self) -> None:
        tool = SharedConsoleHumanInputTool()
        tc = ToolCall(tool_name=tool.name, arguments={})
        res = await tool(tc)
        assert res.error
        assert json.loads(res.content)["error_type"] == "ValidationError"

    @pytest.mark.asyncio
    async def test_handles_eof_and_keyboard_interrupt(self) -> None:
        tool = SharedConsoleHumanInputTool()
        tc = ToolCall(tool_name=tool.name, arguments={"prompt": "Input?"})

        with patch(
            "framework.tools.default.human_input._prompt_human",
            side_effect=EOFError,
        ):
            res_eof = await tool(tc)
        assert res_eof.error
        assert "stdin closed" in res_eof.content

        with patch(
            "framework.tools.default.human_input._prompt_human",
            side_effect=KeyboardInterrupt,
        ):
            res_int = await tool(tc)
        assert res_int.error
        assert "KeyboardInterrupt" in res_int.content