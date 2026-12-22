"""Tests for framework.memory.recipes."""

from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from framework.data_structures import CompleteResult, Task, TaskResult
from framework.data_structures.memory import Episode
from framework.memory.recipes import (
    recency_memory,
    reflective_memory,
    similarity_memory,
)
from framework.memory_stores import JSONMemoryStore


class TestMemoryRecipes:
    def test_recency_memory_uses_json_store(self, tmp_path: Path) -> None:
        mem = recency_memory(path=tmp_path, max_results=3)
        assert isinstance(mem.store, JSONMemoryStore)
        assert mem.store.max_results == 3
        assert mem.metadata_fns == {}

    def test_similarity_memory_uses_qdrant_store(self) -> None:
        with patch("framework.memory.recipes.QdrantMemoryStore") as mock_qdrant:
            mem = similarity_memory(collection="custom_col", max_results=8)

        mock_qdrant.assert_called_once_with(
            collection_name="custom_col",
            max_results=8,
        )
        assert mem.metadata_fns == {}

    @pytest.mark.asyncio
    async def test_reflective_memory_reflects_on_result(self) -> None:
        llm = MagicMock()
        llm.complete = AsyncMock(
            return_value=CompleteResult(
                prompt="ignored",
                response="Always check permissions first.",
            ),
        )
        with patch("framework.memory.recipes.QdrantMemoryStore") as mock_qdrant:
            mem = reflective_memory(
                llm=llm,
                collection="reflections",
                max_results=4,
            )

        mock_qdrant.assert_called_once_with(
            collection_name="reflections",
            max_results=4,
        )
        assert "reflection" in mem.metadata_fns

        task = Task(instruction="Read secret file")
        ep = Episode(
            task=task,
            rollout="tried reading",
            result=TaskResult(task_id=task.id_, content="Success."),
        )
        reflection = await mem.metadata_fns["reflection"](ep)  # type: ignore[misc]
        assert reflection == "Always check permissions first."
        prompt_arg = llm.complete.call_args.args[0]
        assert "Read secret file" in prompt_arg
        assert "Success." in prompt_arg

    @pytest.mark.asyncio
    async def test_reflective_memory_reflects_on_error_and_custom_template(
        self,
    ) -> None:
        llm = MagicMock()
        llm.complete = AsyncMock(
            return_value=CompleteResult(
                prompt="ignored",
                response="Retry with valid JSON.",
            ),
        )
        with patch("framework.memory.recipes.QdrantMemoryStore"):
            mem = reflective_memory(
                llm=llm,
                template="TASK={instruction}|OUT={result}",
            )

        ep = Episode(
            task=Task(instruction="Parse payload"),
            rollout="failed",
            result=None,
            error=ValueError("invalid json"),
        )
        reflection = await mem.metadata_fns["reflection"](ep)  # type: ignore[misc]
        assert reflection == "Retry with valid JSON."
        llm.complete.assert_awaited_once_with(
            "TASK=Parse payload|OUT=The task failed with an error: "
            "ValueError: invalid json",
        )