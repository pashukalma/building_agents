"""ReadFileTool default tool."""
import json
from pathlib import Path
from typing import Any

from ...base.tool import BaseTool
from ...data_structures import ToolCall, ToolCallResult
from ..utils import validate_tool_call_arguments


class ReadFileTool(BaseTool):
    """A tool for reading the contents of a local file."""

    def __init__(self, max_bytes: int = 1_048_576) -> None:
        """Initialize the read-file tool with a maximum file size limit."""
        self.max_bytes = max_bytes

    @property
    def name(self) -> str:
        """Name of the read-file tool."""
        return "from_scratch__read_file"

    @property
    def description(self) -> str:
        """Description of the read-file tool."""
        return "Read the contents of a local file and return them as a string."

    @property
    def parameters_json_schema(self) -> dict[str, Any]:
        """JSON schema for tool parameters."""
        return {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Path to the file to read.",
                },
            },
            "required": ["path"],
        }

    def __call__(
        self,
        tool_call: ToolCall,
        *args: Any,
        **kwargs: Any,
    ) -> ToolCallResult:
        """Execute the read-file tool."""
        if validation_error_details := validate_tool_call_arguments(
            tool_call,
            self.parameters_json_schema,
        ):
            return ToolCallResult(
                tool_call_id=tool_call.id_,
                content=json.dumps(validation_error_details),
                error=True,
            )

        raw_path = tool_call.arguments["path"]
        path = Path(raw_path)

        try:
            file_size = path.stat().st_size
            if file_size > self.max_bytes:
                return ToolCallResult(
                    tool_call_id=tool_call.id_,
                    content=json.dumps(
                        {
                            "error_type": "ValueError",
                            "message": (
                                f"File '{raw_path}' ({file_size} bytes) exceeds "
                                f"limit of {self.max_bytes} bytes."
                            ),
                        },
                    ),
                    error=True,
                )
            content = path.read_text(encoding="utf-8")
        except FileNotFoundError:
            return ToolCallResult(
                tool_call_id=tool_call.id_,
                content=json.dumps(
                    {
                        "error_type": "FileNotFoundError",
                        "message": f"File not found: '{raw_path}'.",
                    },
                ),
                error=True,
            )
        except UnicodeDecodeError as e:
            return ToolCallResult(
                tool_call_id=tool_call.id_,
                content=json.dumps(
                    {
                        "error_type": "UnicodeDecodeError",
                        "message": f"File is not valid UTF-8: {e}",
                    },
                ),
                error=True,
            )
        except OSError as e:
            return ToolCallResult(
                tool_call_id=tool_call.id_,
                content=json.dumps(
                    {"error_type": "OSError", "message": str(e)},
                ),
                error=True,
            )

        return ToolCallResult(
            tool_call_id=tool_call.id_,
            content=content,
            error=False,
        )