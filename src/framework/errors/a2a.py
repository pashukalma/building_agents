"""Errors for the A2A subsystem."""
from .core import LLMAgentsError

class A2AError(LLMAgentsError):
    """Base error for all A2A-related exceptions."""

class A2AAgentCardMissingInterfaceError(A2AError):
    """Raised when an AgentCard declares no supported interfaces."""