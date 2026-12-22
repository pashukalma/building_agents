"""Tests for framework.memory_stores.qdrant.utils."""

from datetime import datetime, timezone

import pytest
from pydantic import ValidationError
from qdrant_client import models

from framework.data_structures.agent import Task
from framework.data_structures.memory import Episode
from framework.memory_stores.qdrant.errors import (
    QdrantEpisodeJsonMissingError,
    QdrantPointPayloadMissingError,
)
from framework.memory_stores.qdrant.utils import (
    episode_to_qdrant_point_struct,
    qdrant_point_to_episode,
)


class TestEpisodeToQdrantPointStruct:
    def test_converts_episode_fields_and_payload(self) -> None:
        ts = datetime(2026, 6, 15, 8, 30, 0, tzinfo=timezone.utc)
        ep = Episode(
            id_="ep-1",
            task=Task(instruction="Check deploy"),
            rollout="checked logs",
            completed_at=ts,
        )
        point = episode_to_qdrant_point_struct(
            episode=ep,
            text="Check deploy",
            vector_field="dense",
            model_name="BAAI/bge-small-en-v1.5",
        )
        assert point.id == "ep-1"
        assert isinstance(point.vector, dict)
        assert point.vector["dense"] == models.Document(
            text="Check deploy",
            model="BAAI/bge-small-en-v1.5",
        )
        assert point.payload is not None
        assert point.payload["completed_at"] == ts.timestamp()
        assert (
            Episode.model_validate_json(point.payload["episode_json"]).id_
            == "ep-1"
        )

    def test_naive_completed_at_normalized_to_utc(self) -> None:
        naive = datetime(2026, 6, 15, 8, 30, 0)
        aware = naive.replace(tzinfo=timezone.utc)
        ep = Episode(
            id_="ep-2",
            task=Task(instruction="Naive timestamp"),
            rollout="",
            completed_at=naive,
        )
        point = episode_to_qdrant_point_struct(ep, "text", "dense", "model")
        assert point.payload is not None
        assert point.payload["completed_at"] == aware.timestamp()


class TestQdrantPointToEpisode:
    def test_record_round_trip(self) -> None:
        ts = datetime(2026, 6, 15, 8, 30, 0, tzinfo=timezone.utc)
        ep = Episode(
            id_="ep-3",
            task=Task(instruction="Run tests"),
            rollout="all passed",
            completed_at=ts,
        )
        point = episode_to_qdrant_point_struct(ep, "Run tests", "dense", "model")
        record = models.Record(id=point.id, payload=point.payload)

        restored = qdrant_point_to_episode(record)
        assert restored.id_ == ep.id_
        assert restored.task.instruction == "Run tests"
        assert restored.rollout == "all passed"

    def test_scored_point_round_trip(self) -> None:
        ep = Episode(id_="ep-4", task=Task(instruction="Search hit"), rollout="")
        point = episode_to_qdrant_point_struct(ep, "Search hit", "dense", "model")
        scored = models.ScoredPoint(
            id=point.id,
            version=1,
            score=0.95,
            payload=point.payload,
        )
        restored = qdrant_point_to_episode(scored)
        assert restored.id_ == "ep-4"

    def test_missing_payload_raises(self) -> None:
        record = models.Record(id="bad-1", payload=None)
        with pytest.raises(QdrantPointPayloadMissingError, match="bad-1"):
            qdrant_point_to_episode(record)

    def test_missing_episode_json_key_raises(self) -> None:
        record = models.Record(id="bad-2", payload={"completed_at": 123.0})
        with pytest.raises(QdrantEpisodeJsonMissingError, match="episode_json"):
            qdrant_point_to_episode(record)

    def test_invalid_episode_json_raises_validation_error(self) -> None:
        record = models.Record(id="bad-3", payload={"episode_json": "{not-json"})
        with pytest.raises(ValidationError):
            qdrant_point_to_episode(record)