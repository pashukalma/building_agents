"""Tests for framework.data_structures.memory."""

from datetime import datetime, timezone
import uuid

from framework.data_structures.agent import Task, TaskResult
from framework.data_structures.memory import (
    Episode,
    EpisodeFormatMode,
    RecallMode,
)


class TestMemoryEnums:
    def test_recall_mode_values(self) -> None:
        assert RecallMode.RECENT.value == "recent"
        assert RecallMode.SEARCH.value == "search"

    def test_format_mode_values(self) -> None:
        assert EpisodeFormatMode.XML.value == "xml"
        assert EpisodeFormatMode.CONCAT.value == "concat"


class TestEpisode:
    def test_defaults_and_id(self) -> None:
        ep = Episode(task=Task(instruction="Check logs"), rollout="step 1")
        assert str(uuid.UUID(ep.id_)) == ep.id_
        assert ep.result is None
        assert ep.error is None
        assert ep.metadata == {}
        assert ep.completed_at.tzinfo == timezone.utc

    def test_error_serializer_converts_exception_to_string(self) -> None:
        ep = Episode(
            task=Task(instruction="Fail gracefully"),
            rollout="oops",
            error=ValueError("bad input"),
        )
        dumped = ep.model_dump_json()
        restored = Episode.model_validate_json(dumped)
        assert restored.error == "ValueError: bad input"

    def test_error_serializer_preserves_string_and_none(self) -> None:
        ep_str = Episode(
            task=Task(instruction="a"),
            rollout="",
            error="RuntimeError: boom",
        )
        assert Episode.model_validate_json(ep_str.model_dump_json()).error == (
            "RuntimeError: boom"
        )

        ep_none = Episode(task=Task(instruction="b"), rollout="", error=None)
        assert Episode.model_validate_json(ep_none.model_dump_json()).error is None

    def test_format_xml_escapes_and_excludes_default_fields(self) -> None:
        ts = datetime(2026, 12, 22, 10, 30, 0, tzinfo=timezone.utc)
        task = Task(instruction="Compare a < b & c > d")
        result = TaskResult(task_id=task.id_, content="Done")
        ep = Episode(
            id_="ep-secret",
            task=task,
            rollout="hidden rollout",
            result=result,
            error=RuntimeError("x < y"),
            metadata={"env": "dev & staging"},
            completed_at=ts,
        )
        xml = ep.format(EpisodeFormatMode.XML)
        assert xml.startswith("<episode>")
        assert xml.endswith("</episode>")
        assert "ep-secret" not in xml
        assert "hidden rollout" not in xml
        assert "a &lt; b &amp; c &gt; d" in xml
        assert "<completed_at>2026-12-22 10:30:00</completed_at>" in xml
        assert "<error>RuntimeError: x &lt; y</error>" in xml
        assert '<metadata key="env">dev &amp; staging</metadata>' in xml
        assert str(ep) == xml

    def test_format_concat_with_custom_exclude(self) -> None:
        ts = datetime(2026, 12, 22, 10, 30, 0, tzinfo=timezone.utc)
        ep = Episode(
            id_="ep-1",
            task=Task(instruction="Ping host"),
            rollout="trace",
            metadata={"host": "local"},
            error=TimeoutError("timed out"),
            completed_at=ts,
        )
        text = ep.format(
            mode=EpisodeFormatMode.CONCAT,
            exclude={"id_", "rollout"},
        )
        assert "ep-1" not in text
        assert "trace" not in text
        assert "task: Ping host" in text
        assert "host=local" in text
        assert "error TimeoutError: timed out" in text
        assert "completed_at 2026-12-22 10:30:00" in text