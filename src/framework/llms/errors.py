"""Errors for Gemini integration."""
from framework.errors.core import LLMAgentsFromScratchError

class GeminiIntegrationError(LLMAgentsFromScratchError):
    """Base error for all Gemini integration exceptions."""

class DataConversionError(GeminiIntegrationError):
    """Errors related to converting data structures to/from Gemini format."""

class StructuredOutputError(GeminiIntegrationError):
    """The model returned no parseable structured output."""


__all__ = [
    "GeminiIntegrationError",
    "DataConversionError",
    "StructuredOutputError",
]