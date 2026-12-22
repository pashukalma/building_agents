"""Errors and warnings for episodic memory."""
from .core import LLMAgentsError, LLMAgentsWarning

class MemoryStoreWarning(LLMAgentsWarning):
    """Base warning for all memory-store-related warnings."""

class MaxResultsExceededWarning(MemoryStoreWarning):
    """Emitted when a store returns more results than ``max_results``."""

class MemoryStoreError(LLMAgentsError):
    """Base error for all memory-store-related exceptions."""

class EpisodeNotFoundError(MemoryStoreError):
    """Raised when delete()/update() targets an episode ID not in the store."""