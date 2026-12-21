''' Base memory store class '''

import warnings
from abc import ABC, abstractmethod
from typing import Any

from ..data_structures.memory import Episode, RecallMode 
from ..errors import MaxReultExceededWarning

class BaseMemoryStore(ABC):
    """
    Abstract Base Class for episodic memory stores on the platform.

    Subclasses responsible for two things:
    1. durable persistance; write episodes to the substrate, including any preprocessing required by that substrate (embedding, indexing, tokenization)
    2. retrieval of episodes from the substrate.

    The public retrieval interface is recall(), subclasses must not override it, they implement _read_recent and _search instead.
    """
    def __init__(
        self,
        max_results: int = 5,
        recall_mode: RecallMode = RecallMode.SEARCH,
    ) -> None:
        """
        Initializes the base memory store.

        Args:
            max_results (int): Maximum number of records to retrieve.
            recall_mode (RecallMode): Strategy (RECENT or SEARCH) for querying memories.
        """
        self.max_results = max_results
        self.recall_mode = recall_mode

    @abstractmethod
    async def write(self, episode: Episode) -> None:
        """
        Write an episode to the memory store.
        """
        pass

    @abstractmethod
    async def _read_recent(self, n: int) -> list[Episode]:
        """
        Return the N most recently recorded episodes.
        """
        pass

    @abstractmethod
    async def _read_all(self) -> list[Episode]:
        """
        Return all episodes.
        """
        pass

    @abstractmethod
    async def _search(
        self,
        query: str,
        **kwargs: Any
    ) -> list[Episode]:
        """
        Query and search for matching episodes inside the store.
        """
        pass

    @abstractmethod
    async def delete(self, id_: Episode) -> None:
        """
        Delete an episode from the memory store by its unique identifier.
        """
        pass

    @abstractmethod
    async def update(self, episode: Episode) -> None:
        """
        Update an episode in the memory store.
        """
        pass

    @abstractmethod
    async def count() -> int:
        """
        Return the total number of episodes in the memory store.
        """
        pass

    @abstractmethod
    async def summary(self) -> str:
        """
        Return a structured text summary of the episodes in the memory store.
        """
        pass

    async def recall(
        self,
        query: str,
        **kwargs: Any
    ) -> list[Episode]:
        """
        Retrieves stored episodes depending on the active recall mode configuration.
        """
        if self.recall_mode == RecallMode.RECENT:
            results = await self._read_recent(self.max_results)
        else:
            results = await self._search(query, **kwargs)

        if len(results) > self.max_results:
            warnings.warn(f'{type(self).__name__}._search returned {len(results)} results, truncating to {self.max_results}')
        return results[:self.max_results]