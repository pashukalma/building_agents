"""Tests for framework.tools.default.interpreter."""

import json
from pathlib import Path

from framework.data_structures import ToolCall
from framework.tools.default.interpreter import PythonInterpreterTool


class TestPythonInterpreterTool:
    def test_metadata(self) -> None:
        tool = PythonInterpreterTool(timeout=5.0)
        assert tool.name == "from_scratch__python_interpreter"
        assert tool.timeout == 5.0

    def test_executes_inline_code_with_stdin_and_cwd(self, tmp_path: Path) -> None:
        (tmp_path / "helper_mod.py").write_text("VALUE = 40\n", encoding="utf-8")
        tool = PythonInterpreterTool()
        tc = ToolCall(
            tool_name=tool.name,
            arguments={
                "code": (
                    "import sys\n"
                    "import helper_mod\n"
                    "n = int(sys.stdin.read().strip())\n"
                    "print(helper_mod.VALUE + n)\n"
                ),
                "stdin": "2\n",
                "cwd": str(tmp_path),
            },
        )
        res = tool(tc)
        assert not res.error
        assert res.content.strip() == "42"

    def test_executes_script_file(self, tmp_path: Path) -> None:
        script = tmp_path / "hello.py"
        script.write_text("print('hi from file')\n", encoding="utf-8")
        tool = PythonInterpreterTool()
        tc = ToolCall(tool_name=tool.name, arguments={"path": str(script)})
        res = tool(tc)
        assert not res.error
        assert res.content.strip() == "hi from file"

    def test_missing_path_and_code_returns_value_error(self) -> None:
        tool = PythonInterpreterTool()
        tc = ToolCall(tool_name=tool.name, arguments={})
        res = tool(tc)
        assert res.error
        payload = json.loads(res.content)
        assert payload["error_type"] == "ValueError"

    def test_missing_cwd_returns_file_not_found(self, tmp_path: Path) -> None:
        tool = PythonInterpreterTool()
        tc = ToolCall(
            tool_name=tool.name,
            arguments={"code": "print(1)", "cwd": str(tmp_path / "nope")},
        )
        res = tool(tc)
        assert res.error
        payload = json.loads(res.content)
        assert payload["error_type"] == "FileNotFoundError"

    def test_missing_script_returns_file_not_found(self, tmp_path: Path) -> None:
        tool = PythonInterpreterTool()
        tc = ToolCall(
            tool_name=tool.name,
            arguments={"path": str(tmp_path / "missing.py")},
        )
        res = tool(tc)
        assert res.error
        payload = json.loads(res.content)
        assert payload["error_type"] == "FileNotFoundError"

    def test_nonzero_exit_returns_runtime_error_with_stderr(self) -> None:
        tool = PythonInterpreterTool()
        tc = ToolCall(
            tool_name=tool.name,
            arguments={"code": "import sys; sys.stderr.write('boom'); sys.exit(1)"},
        )
        res = tool(tc)
        assert res.error
        payload = json.loads(res.content)
        assert payload["error_type"] == "RuntimeError"
        assert "boom" in payload["message"]

    def test_timeout_returns_timeout_error(self) -> None:
        tool = PythonInterpreterTool(timeout=0.1)
        tc = ToolCall(
            tool_name=tool.name,
            arguments={"code": "import time; time.sleep(5)"},
        )
        res = tool(tc)
        assert res.error
        payload = json.loads(res.content)
        assert payload["error_type"] == "TimeoutError"

    def test_validation_error_on_bad_type(self) -> None:
        tool = PythonInterpreterTool()
        tc = ToolCall(tool_name=tool.name, arguments={"code": 123})
        res = tool(tc)
        assert res.error
        assert json.loads(res.content)["error_type"] == "ValidationError"