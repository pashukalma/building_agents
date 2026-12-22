"""Tests for framework.base.llm."""

from collections.abc import Sequence
from typing import Any

import pytest
from pydantic import BaseModel

from framework.base.llm import LLM, BaseLLM, StructuredOutputType
from framework.base.tool import Tool
from framework.data_structures.llm import ChatMessage, ChatRole, CompleteResult
from framework.data_structures.tool import ToolCallResult


class _DummyOutput(BaseModel):
    value: int


class _ConcreteLLM(BaseLLM):
    async def complete(self, prompt: str, **kwargs: Any) -> CompleteResult:
        return CompleteResult(prompt=prompt, response=f"echo:{prompt}")

    async def structured_output(
        self,
        prompt: str,
        mdl: type[StructuredOutputType],
        **kwargs: Any,
    ) -> StructuredOutputType:
        return mdl.model_validate({"value": 42})

    async def chat(
        self,
        input: str,
        chat_history: Sequence[ChatMessage] | None = None,
        tools: Sequence[Tool] | None = None,
        **kwargs: Any,
    ) -> tuple[ChatMessage, ChatMessage]:
        user = ChatMessage(role=ChatRole.USER, content=input)
        assistant = ChatMessage(role=ChatRole.ASSISTANT, content="ok")
        return user, assistant

    async def continue_chat_with_tool_results(
        self,
        tool_results: Sequence[ToolCallResult] | None = None,
        chat_history: Sequence[ChatMessage] | None = None,
        tools: Sequence[Tool] | None = None,
        **kwargs: Any,
    ) -> tuple[list[ChatMessage], ChatMessage]:
        msgs = [
            ChatMessage.from_tool_call_result(r) for r in (tool_results or [])
        ]
        return msgs, ChatMessage(role=ChatRole.ASSISTANT, content="done")


class TestBaseLLM:
    def test_llm_alias_points_to_base_llm(self) -> None:
        assert LLM is BaseLLM

    def test_cannot_instantiate_abstract_class(self) -> None:
        with pytest.raises(TypeError):
            BaseLLM()  # type: ignore[abstract]

    def test_cannot_instantiate_incomplete_subclass(self) -> None:
        class _IncompleteLLM(BaseLLM):
            async def complete(
                self,
                prompt: str,
                **kwargs: Any,
            ) -> CompleteResult:
                return CompleteResult(prompt=prompt, response="")

        with pytest.raises(TypeError):
            _IncompleteLLM()  # type: ignore[abstract]

    @pytest.mark.asyncio
    async def test_concrete_subclass_implements_interface(self) -> None:
        llm = _ConcreteLLM()
        res = await llm.complete("hi")
        assert res.response == "echo:hi"

        parsed = await llm.structured_output("num", _DummyOutput)
        assert parsed.value == 42

        user, assistant = await llm.chat("hello")
        assert user.role == ChatRole.USER
        assert assistant.role == ChatRole.ASSISTANT

        tool_msgs, final = await llm.continue_chat_with_tool_results(
            [ToolCallResult(tool_call_id="c1", content="ok")],
        )
        assert len(tool_msgs) == 1
        assert final.content == "done"