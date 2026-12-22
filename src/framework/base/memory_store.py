"""Base memory store class."""

from abc import ABC, abstractmethod
from typing import Any
import warnings

from ..data_structures.memory import Episode, RecallMode


class BaseMemoryStore(ABC):
    """Abstract Base Class for episodic memory stores on the platform.

    Subclasses are responsible for:
    1. Durable persistence: write episodes to the substrate, including any
       preprocessing required (embedding, indexing, tokenization).
    2. Retrieval of episodes from the substrate.

    The public retrieval interface is ``recall()``; subclasses must not
    override it and should implement ``_read_recent`` and ``_search`` instead.
    """

    def __init__(
        self,
        max_results: int = 5,
        recall_mode: RecallMode = RecallMode.SEARCH,
    ) -> None:
        """Initialize the base memory store.

        Args:
            max_results: Maximum number of records to retrieve.
            recall_mode: Strategy (RECENT or SEARCH) for querying memories.
        """
        self.max_results = max_results
        self.recall_mode = recall_mode

    @abstractmethod
    async def write(self, episode: Episode) -> None:
        """Write an episode to the memory store."""

    @abstractmethod
    async def _read_recent(self, n: int) -> list[Episode]:
        """Return the N most recently recorded episodes."""

    @abstractmethod
    async def _search(
        self,
        query: str,
        **kwargs: Any,
    ) -> list[Episode]:
        """Query and search for matching episodes inside the store."""

    @abstractmethod
    async def delete(self, id_: str) -> None:
        """Delete an episode from the memory store by its unique identifier."""

    @abstractmethod
    async def update(self, episode: Episode) -> None:
        """Update an episode in the memory store."""

    @abstractmethod
    async def count(self) -> int:
        """Return the total number of episodes in the memory store."""

    @abstractmethod
    async def summary(self) -> str:
        """Return a structured text summary of the episodes in the store."""

    async def recall(
        self,
        query: str,
        **kwargs: Any,
    ) -> list[Episode]:
        """Retrieve stored episodes according to the active recall mode."""
        if self.recall_mode == RecallMode.RECENT:
            results = await self._read_recent(self.max_results)
        else:
            results = await self._search(query, **kwargs)

        if len(results) > self.max_results:
            warnings.warn(
                f"{type(self).__name__} returned {len(results)} results; "
                f"truncating to {self.max_results}.",
                UserWarning,
                stacklevel=2,
            )
        return results[: self.max_results]