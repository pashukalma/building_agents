"""Base Error Class for LLM Agents"""
class LLMAgentsError(Exception):
    """Base error for all llm agents exceptions."""

class LLMAgentsWarning(Warning):
    """Base warning for all llm agents warnings."""

class MissingExtraError(LLMAgentsError):
    """Raises when an extra is not installed."""