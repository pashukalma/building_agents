"""Tests for framework.memory_stores.qdrant.utils."""

from datetime import datetime, timezone

import pytest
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


class TestQdrantUtils:
    def test_episode_to_point_and_back_round_trip(self) -> None:
        ts = datetime(2026, 6, 15, 8, 0, 0, tzinfo=timezone.utc)
        ep = Episode(
            id_="ep-1",
            task=Task(instruction="Check deploy"),
            rollout="checked",
            completed_at=ts,
        )
        point = episode_to_qdrant_point_struct(
            episode=ep,
            text="Check deploy",
            vector_field="dense",
            model_name="BAAI/bge-small-en-v1.5",
        )
        assert point.id == "ep-1"
        assert point.payload is not None
        assert point.payload["completed_at"] == ts.timestamp()

        record = models.Record(id=point.id, payload=point.payload)
        restored = qdrant_point_to_episode(record)
        assert restored.id_ == ep.id_
        assert restored.task.instruction == "Check deploy"

    def test_naive_completed_at_treated_as_utc(self) -> None:
        naive = datetime(2026, 6, 15, 8, 0, 0)
        aware = naive.replace(tzinfo=timezone.utc)
        ep = Episode(
            id_="ep-2",
            task=Task(instruction="Naive ts"),
            rollout="",
            completed_at=naive,
        )
        point = episode_to_qdrant_point_struct(ep, "text", "dense", "model")
        assert point.payload is not None
        assert point.payload["completed_at"] == aware.timestamp()

    def test_missing_payload_raises(self) -> None:
        record = models.Record(id="bad-1", payload=None)
        with pytest.raises(QdrantPointPayloadMissingError):
            qdrant_point_to_episode(record)

    def test_missing_episode_json_key_raises(self) -> None:
        record = models.Record(id="bad-2", payload={"other": "value"})
        with pytest.raises(QdrantEpisodeJsonMissingError):
            qdrant_point_to_episode(record)