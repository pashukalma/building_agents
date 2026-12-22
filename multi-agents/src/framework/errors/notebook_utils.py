"""Errors for notebook utils."""
from .core import LLMAgentsError

class NotebookUtilsError(LLMAgentsError):
    """Base error for all notebook-utils-related exceptions."""

class UnsupportedProviderError(NotebookUtilsError):
    """Raises when an LLM provider is unknown or not yet implemented."""

__all__ = ["NotebookUtilsError", "UnsupportedProviderError"]
