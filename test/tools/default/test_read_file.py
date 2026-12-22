"""Tests for framework.tools.default.read_file."""

import json
from pathlib import Path

from framework.data_structures import ToolCall
from framework.tools.default.read_file import ReadFileTool


class TestReadFileTool:
    def test_metadata_and_reads_utf8_file(self, tmp_path: Path) -> None:
        f = tmp_path / "note.txt"
        f.write_text("hello world\n", encoding="utf-8")
        tool = ReadFileTool()
        assert tool.name == "from_scratch__read_file"
        tc = ToolCall(tool_name=tool.name, arguments={"path": str(f)})
        res = tool(tc)
        assert not res.error
        assert res.content == "hello world\n"

    def test_validation_error_on_missing_path(self) -> None:
        tool = ReadFileTool()
        tc = ToolCall(tool_name=tool.name, arguments={})
        res = tool(tc)
        assert res.error
        assert json.loads(res.content)["error_type"] == "ValidationError"

    def test_exceeds_max_bytes_returns_value_error(self, tmp_path: Path) -> None:
        f = tmp_path / "big.txt"
        f.write_text("a" * 20, encoding="utf-8")
        tool = ReadFileTool(max_bytes=10)
        tc = ToolCall(tool_name=tool.name, arguments={"path": str(f)})
        res = tool(tc)
        assert res.error
        payload = json.loads(res.content)
        assert payload["error_type"] == "ValueError"
        assert "exceeds limit" in payload["message"]

    def test_missing_file_returns_file_not_found(self, tmp_path: Path) -> None:
        tool = ReadFileTool()
        tc = ToolCall(
            tool_name=tool.name,
            arguments={"path": str(tmp_path / "ghost.txt")},
        )
        res = tool(tc)
        assert res.error
        assert json.loads(res.content)["error_type"] == "FileNotFoundError"

    def test_non_utf8_file_returns_unicode_decode_error(self, tmp_path: Path) -> None:
        f = tmp_path / "bin.dat"
        f.write_bytes(b"\xff\xfe\x00\x01")
        tool = ReadFileTool()
        tc = ToolCall(tool_name=tool.name, arguments={"path": str(f)})
        res = tool(tc)
        assert res.error
        assert json.loads(res.content)["error_type"] == "UnicodeDecodeError"

    def test_reading_directory_returns_os_error(self, tmp_path: Path) -> None:
        tool = ReadFileTool()
        tc = ToolCall(tool_name=tool.name, arguments={"path": str(tmp_path)})
        res = tool(tc)
        assert res.error
        assert json.loads(res.content)["error_type"] == "OSError"