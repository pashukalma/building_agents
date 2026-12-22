"""Errors for TaskHandler."""

from .core import LLMAgentsError

class TaskHandlerError(LLMAgentsError):
    """Base error for all TaskHandler-related exceptions."""

class RecordMemoryError(TaskHandlerError):
    """Raised when record_memory() is called with invalid arguments."""