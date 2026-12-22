"""Errors for MCP Tools."""
from .core import LLMAgentsError, LLMAgentsWarning

class MCPError(LLMAgentsError):
    """Base error for all MCP-related exceptions."""
    
class MCPWarning(LLMAgentsWarning):
    """Base warning for all MCP-related warnings."""

class MissingMCPServerParamsError(MCPError):
    """Raised when constructing an MCPToolProvider without MCP server params."""