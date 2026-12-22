"""Errors for LLMAgent."""
from .core import LLMAgentsError

class LLMAgentError(LLMAgentsError):
    """Base error for all LLMAgent-related exceptions."""

class MaxStepsReachedError(LLMAgentError):
    """Raised if the maximum number of steps reached in a run() method call."""

class LLMAgentBuilderError(LLMAgentError):
    """Base error for all LLMAgentBuilder-related exceptions."""
