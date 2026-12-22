"""Tests for framework.data_structures.agent."""

import uuid

import pytest
from pydantic import ValidationError

from framework.data_structures.agent import (
    ApprovalResult,
    NextStepDecision,
    RejectedTaskResult,
    Task,
    TaskResult,
    TaskStep,
    TaskStepResult,
)


class TestTask:
    def test_auto_generates_uuid_and_str(self) -> None:
        task = Task(instruction="Summarize notes")
        assert str(uuid.UUID(task.id_)) == task.id_
        assert str(task) == "Summarize notes"

    def test_explicit_id(self) -> None:
        task = Task(id_="task-1", instruction="Do work")
        assert task.id_ == "task-1"


class TestTaskStep:
    def test_auto_generates_uuid_and_str(self) -> None:
        step = TaskStep(task_id="task-1", instruction="Read file")
        assert str(uuid.UUID(step.id_)) == step.id_
        assert step.task_id == "task-1"
        assert str(step) == "Read file"


class TestTaskStepResult:
    def test_fields_and_str(self) -> None:
        res = TaskStepResult(task_step_id="step-1", content="file contents")
        assert res.task_step_id == "step-1"
        assert str(res) == "file contents"


class TestTaskResult:
    def test_fields_and_str(self) -> None:
        res = TaskResult(task_id="task-1", content="final answer")
        assert res.task_id == "task-1"
        assert str(res) == "final answer"


class TestNextStepDecision:
    @pytest.mark.parametrize("kind", ["next_step", "final_result"])
    def test_valid_kinds(self, kind: str) -> None:
        decision = NextStepDecision(kind=kind, content="payload")  # type: ignore[arg-type]
        assert decision.kind == kind
        assert decision.content == "payload"

    def test_invalid_kind_raises(self) -> None:
        with pytest.raises(ValidationError):
            NextStepDecision(kind="unknown", content="x")  # type: ignore[arg-type]


class TestRejectedTaskResult:
    def test_fields(self) -> None:
        rej = RejectedTaskResult(
            failed_result_content="draft",
            feedback="Add citations",
        )
        assert rej.failed_result_content == "draft"
        assert rej.feedback == "Add citations"


class TestApprovalResult:
    def test_approved_str(self) -> None:
        res = ApprovalResult(approved=True, feedback="")
        assert str(res) == "approved"

    def test_rejected_str(self) -> None:
        res = ApprovalResult(approved=False, feedback="Missing test cases")
        assert str(res) == "rejected: Missing test cases"