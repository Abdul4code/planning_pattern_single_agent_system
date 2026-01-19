from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional

from .base_tool import BaseTool, ToolResult


class FileReaderTool(BaseTool):
    """Reads benchmark task files and returns their contents."""

    def __init__(self, tool_name: str = "file_reader", encoding: str = "utf-8") -> None:
        super().__init__(tool_name)
        self.encoding = encoding

    def _run(self, *, path: str) -> ToolResult:
        file_path = Path(path).expanduser().resolve()
        if not file_path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")

        content = file_path.read_text(encoding=self.encoding)
        metadata: Dict[str, str] = {"path": str(file_path)}

        return ToolResult(data=content, metadata=metadata)
