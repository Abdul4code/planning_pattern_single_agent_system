from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from time import perf_counter
from typing import Any, Dict, Optional


@dataclass
class ToolResult:
    """Standardized container for tool invocation outputs."""

    data: Any = None
    stdout: str = ""
    stderr: str = ""
    success: bool = True
    error: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


class ToolExecutionError(RuntimeError):
    """Raised when a tool invocation fails irrecoverably."""


class BaseTool(ABC):
    """Abstract base class for tools with built-in execution accounting."""

    def __init__(self, tool_name: str) -> None:
        self.tool_name = tool_name
        self.call_count = 0
        self.total_execution_time = 0.0

    def invoke(self, *args: Any, **kwargs: Any) -> ToolResult:
        start = perf_counter()
        self.call_count += 1
        try:
            raw_result = self._run(*args, **kwargs)
            if isinstance(raw_result, ToolResult):
                result = raw_result
            else:
                result = ToolResult(data=raw_result)
        except Exception as exc:  # pragma: no cover - safeguard for tool failures
            result = ToolResult(success=False, error=str(exc), stderr=str(exc))
        elapsed = perf_counter() - start
        self.total_execution_time += elapsed
        result.metadata.setdefault("elapsed_time_sec", elapsed)
        result.metadata.setdefault("tool_name", self.tool_name)
        return result

    @abstractmethod
    def _run(self, *args: Any, **kwargs: Any) -> ToolResult:
        """Execute the tool. Should return a ToolResult or raw payload."""
        raise NotImplementedError
