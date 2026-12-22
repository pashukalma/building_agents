"""Tests for framework.agent.llm_agent."""

from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from framework.agent.llm_agent import LLMAgent
from framework.base.tool import AsyncBaseTool, BaseTool
from framework.data_structures import (
    ApprovalResult,
    ChatMessage,
    ChatRole,
    NextStepDecision,
    RejectedTaskResult,
    Task,
    TaskResult,
    TaskStep,
    TaskStepResult,
    ToolCall,
    ToolCallResult,
)
from framework.errors import (
    LLMAgentError,
    MaxStepsReachedError,
    RecordMemoryError,
    TaskHandlerError,
)


class _SyncAddTool(BaseTool):
    @property
    def name(self) -> str:
        return "add"

    @property
    def description(self) -> str:
        return "Adds two numbers."

    @property
    def parameters_json_schema(self) -> dict[str, Any]:
        return {"type": "object", "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}}}

    def __call__(self, tool_call: ToolCall, *args: Any, **kwargs: Any) -> ToolCallResult:
        total = tool_call.arguments["a"] + tool_call.arguments["b"]
        return ToolCallResult(tool_call_id=tool_call.id, content=str(total), error=None)


class _AsyncBoomTool(AsyncBaseTool):
    @property
    def name(self) -> str:
        return "boom"

    @property
    def description(self) -> str:
        return "Always raises."

    @property
    def parameters_json_schema(self) -> dict[str, Any]:
        return {"type": "object", "properties": {}}

    async def __call__(self, tool_call: ToolCall, *args: Any, **kwargs: Any) -> ToolCallResult:
        raise RuntimeError("kaboom")


def _make_llm() -> MagicMock:
    llm = MagicMock()
    llm.chat = AsyncMock()
    llm.structured_output = AsyncMock()
    llm.continue_chat_with_tool_results = AsyncMock()
    return llm


@pytest.fixture(autouse=True)
def _no_disk_skills():
    with patch("framework.agent.llm_agent.discover_skills", return_value={}):
        yield


class TestLLMAgentInit:
    def test_duplicate_tool_names_raise(self) -> None:
        with pytest.raises(LLMAgentError, match="duplicate tool names"):
            LLMAgent(llm=_make_llm(), tools=[_SyncAddTool(), _SyncAddTool()])

    def test_duplicate_subagent_names_raise(self) -> None:
        s1, s2 = MagicMock(), MagicMock()
        s1.name = s2.name = "dup"
        with pytest.raises(LLMAgentError, match="duplicate names"):
            LLMAgent(llm=_make_llm(), subagents=[s1, s2])

    def test_duplicate_a2a_agent_names_raise(self) -> None:
        a1, a2 = MagicMock(), MagicMock()
        a1.name = a2.name = "dup"
        with pytest.raises(LLMAgentError, match="duplicate names"):
            LLMAgent(llm=_make_llm(), a2a_agents=[a1, a2])

    def test_add_tool_and_duplicate_check(self) -> None:
        agent = LLMAgent(llm=_make_llm())
        tool = _SyncAddTool()
        assert agent.add_tool(tool) is agent
        assert agent.tools == [tool]
        with pytest.raises(LLMAgentError, match="already exists"):
            agent.add_tool(tool)


class TestTaskHandlerAndRunLoop:
    @pytest.mark.asyncio
    async def test_run_completes_single_step_without_tools(self) -> None:
        llm = _make_llm()
        llm.chat.return_value = (
            ChatMessage(role=ChatRole.USER, content="Say hi"),
            ChatMessage(role=ChatRole.ASSISTANT, content="Hello!"),
        )
        llm.structured_output.return_value = NextStepDecision(
            kind="final_result",
            content="",
        )

        agent = LLMAgent(llm=llm)
        result = await agent.run(Task(instruction="Say hi"))

        assert isinstance(result, TaskResult)
        assert result.content == "Hello!"
        llm.chat.assert_awaited_once()
        llm.structured_output.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_run_executes_sync_async_and_missing_tool_calls(self) -> None:
        llm = _make_llm()
        tc_add = ToolCall(id="c1", tool_name="add", arguments={"a": 2, "b": 3})
        tc_boom = ToolCall(id="c2", tool_name="boom", arguments={})
        tc_missing = ToolCall(id="c3", tool_name="ghost", arguments={})

        llm.chat.return_value = (
            ChatMessage(role=ChatRole.USER, content="Run tools"),
            ChatMessage(
                role=ChatRole.ASSISTANT,
                content="",
                tool_calls=[tc_add, tc_boom, tc_missing],
            ),
        )
        llm.continue_chat_with_tool_results.return_value = (
            [ChatMessage(role=ChatRole.TOOL, content="{}")],
            ChatMessage(role=ChatRole.ASSISTANT, content="Sum is 5"),
        )

        agent = LLMAgent(llm=llm, tools=[_SyncAddTool(), _AsyncBoomTool()])
        handler = agent.TaskHandler(llm_agent=agent, task=Task(instruction="Run tools"))
        step = TaskStep(task_id=handler.task.id_, instruction="Run tools")

        step_result = await handler.run_step(step)

        assert step_result.content == "Sum is 5"
        assert "=== Task Step Start ===" in handler.rollout

        kwargs = llm.continue_chat_with_tool_results.call_args.kwargs
        results: list[ToolCallResult] = kwargs["tool_call_results"]
        assert results[0].content == "5"
        assert not results[0].error
        assert results[1].error
        assert "kaboom" in str(results[1].content)
        assert results[2].error
        assert "doesn't exist" in str(results[2].content)

    @pytest.mark.asyncio
    async def test_max_steps_reached_raises(self) -> None:
        llm = _make_llm()
        agent = LLMAgent(llm=llm)
        with pytest.raises(MaxStepsReachedError):
            await agent.run(Task(instruction="Stop now"), max_steps=0)

    @pytest.mark.asyncio
    async def test_get_next_step_handles_rejection_without_llm_call(self) -> None:
        llm = _make_llm()
        agent = LLMAgent(llm=llm)
        handler = agent.TaskHandler(llm_agent=agent, task=Task(instruction="Draft"))
        rej = RejectedTaskResult(
            failed_result_content="Bad draft",
            feedback="Add details",
        )
        next_step = await handler.get_next_step(rej)
        assert isinstance(next_step, TaskStep)
        assert "Bad draft" in next_step.instruction
        assert "Add details" in next_step.instruction
        llm.structured_output.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_run_with_approval_rejection_retries_once(self) -> None:
        llm = _make_llm()
        llm.chat.side_effect = [
            (
                ChatMessage(role=ChatRole.USER, content="Write"),
                ChatMessage(role=ChatRole.ASSISTANT, content="Draft 1"),
            ),
            (
                ChatMessage(role=ChatRole.USER, content="Revise"),
                ChatMessage(role=ChatRole.ASSISTANT, content="Draft 2"),
            ),
        ]
        llm.structured_output.return_value = NextStepDecision(
            kind="final_result",
            content="",
        )
        approvals = iter(
            [
                ApprovalResult(approved=False, feedback="Be clearer"),
                ApprovalResult(approved=True, feedback=""),
            ],
        )

        agent = LLMAgent(llm=llm)
        with patch(
            "framework.agent.llm_agent._prompt_for_approval",
            side_effect=lambda _: next(approvals),
        ):
            result = await agent.run(Task(instruction="Write"), with_approval=True)

        assert result.content == "Draft 2"
        assert llm.chat.await_count == 2

    @pytest.mark.asyncio
    async def test_record_memory_requires_result_or_error(self) -> None:
        agent = LLMAgent(llm=_make_llm())
        handler = agent.TaskHandler(llm_agent=agent, task=Task(instruction="x"))
        with pytest.raises(RecordMemoryError):
            await handler.record_memory()

    @pytest.mark.asyncio
    async def test_supervised_handler_complete_reject_and_background_task(self) -> None:
        agent = LLMAgent(llm=_make_llm())
        handler = await agent.run_supervised(Task(instruction="Supervised"))

        with pytest.raises(TaskHandlerError):
            _ = handler.background_task

        res = TaskResult(task_id=handler.task.id_, content="Done")
        rej = handler.reject(res, "Try again")
        assert rej.failed_result_content == "Done"
        assert rej.feedback == "Try again"

        await handler.complete(res)
        assert handler.done()
        assert handler.result().content == "Done"