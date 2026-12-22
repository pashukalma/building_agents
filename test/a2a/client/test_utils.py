"""Tests for framework.a2a.client.utils."""

from types import SimpleNamespace

from framework.a2a.client.utils import (
    TaskState,
    a2a_artifacts_text,
    a2a_parts_text,
    a2a_response_to_tool_call_result,
    a2a_task_to_tool_call_result,
)


def _parts(*texts: str | None) -> list[SimpleNamespace]:
    return [SimpleNamespace(text=t) for t in texts]


def _task(
    state: int,
    task_id: str = "task-1",
    artifact_texts: list[str] | None = None,
    status_texts: list[str] | None = None,
) -> SimpleNamespace:
    artifacts = (
        [SimpleNamespace(parts=_parts(*artifact_texts))]
        if artifact_texts is not None
        else []
    )
    status_msg = (
        SimpleNamespace(parts=_parts(*status_texts))
        if status_texts is not None
        else None
    )
    return SimpleNamespace(
        id=task_id,
        status=SimpleNamespace(state=state, message=status_msg),
        artifacts=artifacts,
    )


class TestTaskStateAndTextHelpers:
    def test_task_state_name_known_and_unknown(self) -> None:
        assert TaskState.Name(1) == "TASK_STATE_COMPLETED"
        assert TaskState.Name(2) == "TASK_STATE_INPUT_REQUIRED"
        assert TaskState.Name(4) == "TASK_STATE_FAILED"
        assert TaskState.Name(99) == "TASK_STATE_UNKNOWN_99"

    def test_a2a_parts_text_skips_empty_and_none(self) -> None:
        assert a2a_parts_text(_parts("a", None, "", "b")) == "a\nb"  # type: ignore[arg-type]

    def test_a2a_artifacts_text_joins_across_artifacts(self) -> None:
        artifacts = [
            SimpleNamespace(parts=_parts("one", "two")),
            SimpleNamespace(parts=_parts(None, "three")),
        ]
        assert a2a_artifacts_text(artifacts) == "one\ntwo\nthree"  # type: ignore[arg-type]


class TestA2AResponseAndTaskConversion:
    def test_none_response_returns_error(self) -> None:
        res = a2a_response_to_tool_call_result(None, "peer", "c1")
        assert res.tool_call_id == "c1"
        assert res.error == "Peer returned no task or message."
        assert res.content is None

    def test_message_response_returns_text(self) -> None:
        resp = SimpleNamespace(
            WhichOneof=lambda _: "message",
            message=SimpleNamespace(parts=_parts("hello", "world")),
            task=None,
        )
        res = a2a_response_to_tool_call_result(resp, "peer", "c2")  # type: ignore[arg-type]
        assert res.error is None
        assert res.content == "hello\nworld"

    def test_unknown_payload_returns_error(self) -> None:
        resp = SimpleNamespace(
            WhichOneof=lambda _: "other",
            message=None,
            task=None,
        )
        res = a2a_response_to_tool_call_result(resp, "peer", "c3")  # type: ignore[arg-type]
        assert res.error == "Peer returned unknown response payload."
        assert res.content is None

    def test_exception_during_conversion_is_caught(self) -> None:
        bad = SimpleNamespace(WhichOneof=lambda _: (_ for _ in ()).throw(RuntimeError("boom")))
        res = a2a_response_to_tool_call_result(bad, "peer", "c4")  # type: ignore[arg-type]
        assert res.error == "RuntimeError: boom"
        assert res.content is None

    def test_task_completed_prefers_artifacts_then_status(self) -> None:
        t_art = _task(1, artifact_texts=["from artifact"], status_texts=["from status"])
        res_art = a2a_task_to_tool_call_result(t_art, "peer", "c5")  # type: ignore[arg-type]
        assert res_art.error is None
        assert res_art.content == "from artifact"

        t_stat = _task(1, artifact_texts=[], status_texts=["from status"])
        res_stat = a2a_task_to_tool_call_result(t_stat, "peer", "c6")  # type: ignore[arg-type]
        assert res_stat.error is None
        assert res_stat.content == "from status"

    def test_task_input_required_formats_template(self) -> None:
        t = _task(2, task_id="remote-42", status_texts=["Which environment?"])
        res = a2a_task_to_tool_call_result(t, "ops-peer", "c7")  # type: ignore[arg-type]
        assert res.error is None
        assert "ops-peer" in str(res.content)
        assert "remote-42" in str(res.content)
        assert "Which environment?" in str(res.content)

    def test_task_failed_returns_error_message(self) -> None:
        t_msg = _task(4, status_texts=["Permission denied"])
        res_msg = a2a_task_to_tool_call_result(t_msg, "peer", "c8")  # type: ignore[arg-type]
        assert res_msg.error == "Permission denied"
        assert res_msg.content is None

        t_no_msg = _task(4, status_texts=None)
        res_no_msg = a2a_task_to_tool_call_result(t_no_msg, "peer", "c9")  # type: ignore[arg-type]
        assert res_no_msg.error == "Task ended in state TASK_STATE_FAILED."
        assert res_no_msg.content is None