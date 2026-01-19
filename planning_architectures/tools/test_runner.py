from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Optional

from .base_tool import BaseTool, ToolResult


class TestRunnerTool(BaseTool):
    """Runs unit tests against a provided solution module."""

    def __init__(self, tool_name: str = "test_runner", python_executable: Optional[str] = None) -> None:
        super().__init__(tool_name)
        self.python_executable = python_executable or sys.executable

    def _run(
        self,
        *,
        solution_code: str,
        tests_code: Optional[str] = None,
        tests_path: Optional[str] = None,
        entry_point: Optional[str] = None,
        timeout: float = 60.0,
    ) -> ToolResult:
        if tests_code is None and tests_path is None:
            raise ValueError("Either tests_code or tests_path must be provided")

        with tempfile.TemporaryDirectory(prefix="planning-tests-") as tmp_dir:
            tmp_path = Path(tmp_dir)
            solution_path = tmp_path / "solution.py"
            solution_path.write_text(solution_code, encoding="utf-8")

            if tests_code is not None:
                test_script_path = tmp_path / "test_solution.py"
                # For HumanEval-style tests with entry_point, construct the full check program
                if entry_point:
                    # Structure: solution code + test code + check() call
                    # This matches how HumanEval's check_correctness works
                    test_script_content = (
                        solution_code + "\n" +
                        tests_code + "\n" +
                        f"check({entry_point})"
                    )
                else:
                    # For generic tests, just use the test code as-is
                    test_script_content = tests_code
                test_script_path.write_text(test_script_content, encoding="utf-8")
            else:
                source_tests_path = Path(tests_path).resolve()
                if source_tests_path.is_dir():
                    shutil.copytree(source_tests_path, tmp_path / "tests", dirs_exist_ok=True)
                    test_script_path = tmp_path / "tests" / "__run_tests__.py"
                    test_script_path.write_text(
                        """import pytest\npytest.main([\".\"])\n""",
                        encoding="utf-8",
                    )
                else:
                    test_script_path = tmp_path / source_tests_path.name
                    shutil.copy2(source_tests_path, test_script_path)

            proc = subprocess.run(
                [self.python_executable, str(test_script_path)],
                capture_output=True,
                text=True,
                timeout=timeout,
                check=False,
            )

        success = proc.returncode == 0
        metadata = {"returncode": proc.returncode}
        if tests_path is not None:
            metadata["tests_path"] = tests_path
        metadata["used_inline_tests"] = tests_code is not None

        return ToolResult(
            data={"returncode": proc.returncode},
            stdout=proc.stdout,
            stderr=proc.stderr,
            success=success,
            error=None if success else proc.stderr.strip() or "Tests failed",
            metadata=metadata,
        )
