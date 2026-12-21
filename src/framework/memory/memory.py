"""Single concrete Memory class."""
import asyncio
import inspect
from typing import Awaitable, Callable, TypeAlias

from framework.base.memory_store import BaseMemoryStore
from framework.data_structures import Task
from framework.data_structures.memory import Episode

MetadataFn: TypeAlias = Callable[[Episode], str | Awaitable[str]]

class Memory:
    """Episodic memory: owns a store and a metadata pipeline."""

    def __init__(
        self,
        store: BaseMemoryStore,
        metadata_fns: dict[str, MetadataFn] | None = None,
    ) -> None:
        """Initialize a Memory instance."""
        self.store = store
        self.metadata_fns = metadata_fns or {}

    async def recall(self, task: Task) -> str:
        """Retrieve relevant past episodes for a task."""
        episodes = await self.store.recall(task.instruction)
        if not episodes:
            return ""
        return "\n".join(str(ep) for ep in episodes)

    async def record(self, episode: Episode) -> None:
        """Persist a completed episode."""
        ep = episode.model_copy(deep=True)
        if self.metadata_fns:

            async def _call(fn: MetadataFn) -> str:
                if inspect.iscoroutinefunction(fn):
                    return await fn(ep)  # type: ignore[no-any-return]
                return fn(ep)  # type: ignore[return-value]

            values = await asyncio.gather(
                *[_call(fn) for fn in self.metadata_fns.values()],
            )
            for key, value in zip(
                self.metadata_fns.keys(),
                values,
                strict=True,
            ):
                ep.metadata[key] = value

        await self.store.write(ep)

    async def summary(self) -> str:
        """Return a human-readable summary of this memory instance."""
        store_summary: str = await self.store.summary()  # type: ignore[no-any-return]
        lines = [store_summary]
        if self.metadata_fns:
            keys = ", ".join(self.metadata_fns.keys())
            lines.append(f"  metadata_fns: {keys}")
        else:
            lines.append("  metadata_fns: none")
        return "\n".join(lines)

    async def delete(self, id_: str) -> None:
        """Delete an episode from the store by its ID."""
        await self.store.delete(id_)

    async def update(self, episode: Episode) -> None:
        """Replace an existing episode in the store."""
        await self.store.update(episode)
