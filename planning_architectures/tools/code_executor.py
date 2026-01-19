from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Optional

from .base_tool import BaseTool, ToolResult


class CodeExecutorTool(BaseTool):
    """Executes Python code snippets in a sandboxed subprocess."""

    def __init__(self, tool_name: str = "code_executor", python_executable: Optional[str] = None) -> None:
        super().__init__(tool_name)
        self.python_executable = python_executable or sys.executable

    def _run(self, *, code: str, timeout: float = 30.0) -> ToolResult:
        with tempfile.TemporaryDirectory(prefix="planning-code-") as tmp_dir:
            script_path = Path(tmp_dir) / "snippet.py"
            script_path.write_text(code, encoding="utf-8")
            proc = subprocess.run(
                [self.python_executable, str(script_path)],
                capture_output=True,
                text=True,
                timeout=timeout,
                check=False,
            )

        success = proc.returncode == 0
        metadata: dict[str, Any] = {"returncode": proc.returncode}
        if not success:
            metadata["error_type"] = "RuntimeError"

        return ToolResult(
            data={"returncode": proc.returncode},
            stdout=proc.stdout,
            stderr=proc.stderr,
            success=success,
            error=None if success else proc.stderr.strip() or "Code execution failed",
            metadata=metadata,
        )
