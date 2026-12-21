"""Errors for Gemini integration."""

class GeminiIntegrationError(Exception):
    """Base error for all Gemini integration exceptions."""
    pass

class DataConversionError(GeminiIntegrationError):
    """Errors related to converting data structures to/from Gemini format."""
    pass

class StructuredOutputError(GeminiIntegrationError):
    """The model returned no parseable structured output."""
    pass

__all__ = [
    "GeminiIntegrationError",
    "DataConversionError",
    "StructuredOutputError",
]