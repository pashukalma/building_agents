"""Tests for framework.llms.utils."""

from types import SimpleNamespace
from typing import Any

import pytest
from google.genai import types

from framework.base.tool import BaseTool
from framework.data_structures.llm import ChatMessage, ChatRole
from framework.data_structures.tool import ToolCall, ToolCallResult
from framework.llms.errors import DataConversionError
from framework.llms.utils import (
    chat_message_to_gemini_content,
    gemini_candidate_to_chat_message,
    tool_to_gemini_tool,
)


class _DummyTool(BaseTool):
    @property
    def name(self) -> str:
        return "get_weather"

    @property
    def description(self) -> str:
        return "Fetch current weather for a city."

    @property
    def parameters_json_schema(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
        }

    def __call__(
        self,
        tool_call: ToolCall,
        *args: Any,
        **kwargs: Any,
    ) -> ToolCallResult:
        return ToolCallResult(tool_call_id=tool_call.id, content="sunny")


class TestGeminiCandidateToChatMessage:
    def test_text_parts_concatenated(self) -> None:
        candidate = SimpleNamespace(
            content=SimpleNamespace(
                parts=[
                    SimpleNamespace(text="Hello, ", function_call=None),
                    SimpleNamespace(text="world!", function_call=None),
                ],
            ),
        )
        msg = gemini_candidate_to_chat_message(candidate)
        assert msg.role == ChatRole.ASSISTANT
        assert msg.content == "Hello, world!"
        assert msg.tool_calls is None

    def test_function_call_part_converted_to_tool_call(self) -> None:
        candidate = SimpleNamespace(
            content=SimpleNamespace(
                parts=[
                    SimpleNamespace(
                        text=None,
                        function_call=SimpleNamespace(
                            id="fc-1",
                            name="get_weather",
                            args={"city": "NYC"},
                        ),
                    ),
                ],
            ),
        )
        msg = gemini_candidate_to_chat_message(candidate)
        assert msg.content == ""
        assert msg.tool_calls is not None
        assert len(msg.tool_calls) == 1
        assert msg.tool_calls[0] == ToolCall(
            id="fc-1",
            tool_name="get_weather",
            arguments={"city": "NYC"},
        )

    def test_function_call_non_dict_args_and_missing_id(self) -> None:
        candidate = SimpleNamespace(
            content=SimpleNamespace(
                parts=[
                    SimpleNamespace(
                        text=None,
                        function_call=SimpleNamespace(
                            id=None,
                            name="ping",
                            args=None,
                        ),
                    ),
                ],
            ),
        )
        msg = gemini_candidate_to_chat_message(candidate)
        assert msg.tool_calls is not None
        assert msg.tool_calls[0].id == ""
        assert msg.tool_calls[0].arguments == {}

    def test_empty_or_missing_content(self) -> None:
        assert gemini_candidate_to_chat_message(SimpleNamespace()).content == ""
        assert (
            gemini_candidate_to_chat_message(
                SimpleNamespace(content=None),
            ).tool_calls
            is None
        )


class TestChatMessageToGeminiContent:
    @pytest.mark.parametrize(
        ("role", "expected_gemini_role"),
        [
            (ChatRole.USER, "user"),
            (ChatRole.ASSISTANT, "model"),
            (ChatRole.SYSTEM, "user"),
        ],
    )
    def test_text_message_role_mapping(
        self,
        role: ChatRole,
        expected_gemini_role: str,
    ) -> None:
        msg = ChatMessage(role=role, content="hello")
        content = chat_message_to_gemini_content(msg)
        assert content.role == expected_gemini_role
        assert content.parts is not None
        assert len(content.parts) == 1
        assert content.parts[0].text == "hello"

    def test_assistant_message_with_tool_calls(self) -> None:
        tc = ToolCall(id="c1", tool_name="get_weather", arguments={"city": "LA"})
        msg = ChatMessage(role=ChatRole.ASSISTANT, content="Checking.", tool_calls=[tc])
        content = chat_message_to_gemini_content(msg)
        assert content.role == "model"
        assert content.parts is not None
        assert len(content.parts) == 2
        assert content.parts[0].text == "Checking."
        assert content.parts[1].function_call is not None
        assert content.parts[1].function_call.name == "get_weather"
        assert content.parts[1].function_call.args == {"city": "LA"}

    def test_tool_message_uses_tool_name_when_present(self) -> None:
        res = ToolCallResult(
            tool_call_id="uuid-123",
            tool_name="get_weather",
            content="72F",
            error=None,
        )
        msg = ChatMessage.from_tool_call_result(res)
        content = chat_message_to_gemini_content(msg)
        assert content.role == "user"
        assert content.parts is not None
        fn_resp = content.parts[0].function_response
        assert fn_resp is not None
        assert fn_resp.name == "get_weather"
        assert fn_resp.response == {"result": "72F", "error": ""}

    def test_tool_message_falls_back_to_tool_call_id(self) -> None:
        res = ToolCallResult(
            tool_call_id="uuid-456",
            tool_name=None,
            content=None,
            error="timeout",
        )
        msg = ChatMessage.from_tool_call_result(res)
        content = chat_message_to_gemini_content(msg)
        assert content.parts is not None
        fn_resp = content.parts[0].function_response
        assert fn_resp is not None
        assert fn_resp.name == "uuid-456"
        assert fn_resp.response == {"result": "", "error": "timeout"}

    def test_invalid_tool_message_json_raises_data_conversion_error(self) -> None:
        msg = ChatMessage(role=ChatRole.TOOL, content="{not-valid-json")
        with pytest.raises(
            DataConversionError,
            match="Unable to build ToolCallResult",
        ):
            chat_message_to_gemini_content(msg)


class TestToolToGeminiTool:
    def test_converts_tool_declaration(self) -> None:
        gemini_tool = tool_to_gemini_tool(_DummyTool())
        assert isinstance(gemini_tool, types.Tool)
        assert gemini_tool.function_declarations is not None
        assert len(gemini_tool.function_declarations) == 1
        decl = gemini_tool.function_declarations[0]
        assert decl.name == "get_weather"
        assert decl.description == "Fetch current weather for a city."
        assert decl.parameters is not None