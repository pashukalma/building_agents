"""JSONL-file-backed episodic memory store."""

from pathlib import Path
from typing import Any

from framework.base.memory_store import BaseMemoryStore
from framework.data_structures.memory import Episode, RecallMode
from framework.errors import EpisodeNotFoundError

class JSONMemoryStore(BaseMemoryStore):
    """Episodic memory store backed by a JSONL file on disk."""

    def __init__(
        self,
        dir: Path,
        filename: str = "episodes.jsonl",
        max_results: int = 5,
        recall_mode: RecallMode = RecallMode.RECENT,
    ) -> None:
        """Initialize a JSONMemoryStore."""
        super().__init__(max_results=max_results, recall_mode=recall_mode)
        self.path = dir / filename
        self._episodes: list[Episode] = self._load()

    def _load(self) -> list[Episode]:
        if not self.path.exists():
            return []
        with open(self.path) as f:
            return [
                Episode.model_validate_json(line) for line in f if line.strip()
            ]

    async def write(self, episode: Episode) -> None:
        """Persist an episode to the store."""
        self._episodes.append(episode)
        with open(self.path, "a") as f:
            f.write(episode.model_dump_json() + "\n")

    async def _read_recent(self, n: int) -> list[Episode]:
        """Return the N most recently recorded episodes."""
        return sorted(
            self._episodes,
            key=lambda e: e.completed_at,
            reverse=True,
        )[:n]

    async def count(self) -> int:
        """Return the total number of episodes in the store."""
        return len(self._episodes)

    async def summary(self) -> str:
        """Return a human-readable summary of the store contents."""
        total = len(self._episodes)
        lines = [f"JSONMemoryStore: {total} episodes | path={self.path}"]
        if total > 0:
            by_time = sorted(
                self._episodes,
                key=lambda e: e.completed_at,
            )
            oldest = by_time[0]
            newest = by_time[-1]
            lines.append(
                f"  newest: {str(newest.completed_at)[:19]}"
                f" | {newest.task.instruction[:60]}",
            )
            lines.append(
                f"  oldest: {str(oldest.completed_at)[:19]}"
                f" | {oldest.task.instruction[:60]}",
            )
        return "\n".join(lines)

    def _rewrite_jsonl(self) -> None:
        with open(self.path, "w") as f:
            for ep in self._episodes:
                f.write(ep.model_dump_json() + "\n")

    async def delete(self, id_: str) -> None:
        """Delete an episode by its unique identifier."""
        idx = next(
            (i for i, ep in enumerate(self._episodes) if ep.id_ == id_),
            None,
        )
        if idx is None:
            raise EpisodeNotFoundError(
                f"Episode '{id_}' not found in JSONMemoryStore.",
            )
        self._episodes.pop(idx)
        self._rewrite_jsonl()

    async def update(self, episode: Episode) -> None:
        """Replace an existing episode with an updated version."""
        for i, ep in enumerate(self._episodes):
            if ep.id_ == episode.id_:
                self._episodes[i] = episode
                self._rewrite_jsonl()
                return
        raise EpisodeNotFoundError(
            f"Episode '{episode.id_}' not found in JSONMemoryStore.",
        )

    async def _search(
        self,
        query: str,
        **kwargs: Any,
    ) -> list[Episode]:
        """Raise ``NotImplementedError`` — this store does not embed episodes."""
        raise NotImplementedError(
            "JSONMemoryStore does not support similarity search. "
            "Use a vector-backed store instead.",
        )
