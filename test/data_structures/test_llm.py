"""Tests for framework.data_structures.llm."""

from framework.data_structures.llm import ChatMessage, ChatRole, CompleteResult
from framework.data_structures.tool import ToolCall, ToolCallResult


class TestChatRole:
    def test_enum_values(self) -> None:
        assert ChatRole.USER.value == "user"
        assert ChatRole.ASSISTANT.value == "assistant"
        assert ChatRole.SYSTEM.value == "system"
        assert ChatRole.TOOL.value == "tool"


class TestChatMessage:
    def test_basic_message_defaults(self) -> None:
        msg = ChatMessage(role=ChatRole.USER, content="Hello")
        assert msg.role == ChatRole.USER
        assert msg.content == "Hello"
        assert msg.tool_calls is None

    def test_assistant_with_tool_calls(self) -> None:
        tc = ToolCall(id="c1", tool_name="lookup", arguments={"q": "x"})
        msg = ChatMessage(role=ChatRole.ASSISTANT, content="", tool_calls=[tc])
        assert msg.tool_calls == [tc]

    def test_from_tool_call_result(self) -> None:
        res = ToolCallResult(
            tool_call_id="c1",
            tool_name="lookup",
            content="found it",
            error=None,
        )
        msg = ChatMessage.from_tool_call_result(res)
        assert msg.role == ChatRole.TOOL
        assert ToolCallResult.model_validate_json(msg.content) == res


class TestCompleteResult:
    def test_fields(self) -> None:
        cr = CompleteResult(prompt="hi", response="hello")
        assert cr.prompt == "hi"
        assert cr.response == "hello"