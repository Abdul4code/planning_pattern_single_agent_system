from __future__ import annotations

from dataclasses import dataclass, field
from time import perf_counter
from typing import Any, Dict, Optional


@dataclass
class RunResult:
    """Container for per-run metrics and optional artifacts."""

    architecture_name: str
    task_id: str
    success: bool
    total_token_count: int
    num_llm_calls: int
    execution_time_sec: float
    tool_call_count: int
    tool_call_breakdown: Dict[str, int]
    input_token_count: int = 0
    output_token_count: int = 0
    prompt_token_count: int = 0
    # tool_token_counts removed
    error_log: Optional[str] = None
    artifacts: Dict[str, Any] = field(default_factory=dict)


class MetricsTracker:
    """Tracks LLM and tool usage for a single architecture run."""

    def __init__(self, architecture_name: str, task_id: str) -> None:
        self.architecture_name = architecture_name
        self.task_id = task_id
        self.total_token_count = 0
        self.num_llm_calls = 0
        self.tool_call_count = 0
        self.tool_call_breakdown: Dict[str, int] = {}
        self.input_token_count = 0
        self.output_token_count = 0
        self.prompt_token_count = 0

    def record_prompt_tokens(self, prompt_token_count: int) -> None:
        self.prompt_token_count = prompt_token_count
        # tool_token_counts removed
        self._start_time: Optional[float] = None
        self._end_time: Optional[float] = None
        self._finalized = False

    def start(self) -> None:
        if self._start_time is not None:
            raise RuntimeError("Metrics tracking already started")
        self._start_time = perf_counter()

    def stop(self) -> None:
        if self._start_time is None:
            raise RuntimeError("Metrics tracking has not started")
        if self._end_time is None:
            self._end_time = perf_counter()

    def record_llm_tokens(self, token_count: int, *, input_tokens: int = 0, output_tokens: int = 0, tool_name: Optional[str] = None) -> None:
        self.total_token_count += max(token_count, 0)
        self.input_token_count += max(input_tokens, 0)
        self.output_token_count += max(output_tokens, 0)
        self.num_llm_calls += 1
        # tool_token_counts logic removed

    def record_tool_invocation(self, tool_name: str) -> None:
        self.tool_call_count += 1
        self.tool_call_breakdown[tool_name] = self.tool_call_breakdown.get(tool_name, 0) + 1

    def merge_tool_breakdown(self, breakdown: Dict[str, int]) -> None:
        for name, count in breakdown.items():
            self.tool_call_breakdown[name] = self.tool_call_breakdown.get(name, 0) + count
        self.tool_call_count = sum(self.tool_call_breakdown.values())

    def finalize(
        self,
        *,
        success: bool,
        error_log: Optional[str] = None,
        artifacts: Optional[Dict[str, Any]] = None,
    ) -> RunResult:
        if self._finalized:
            raise RuntimeError("MetricsTracker already finalized")
        self.stop()
        self._finalized = True

        execution_time_sec = 0.0
        if self._start_time is not None and self._end_time is not None:
            execution_time_sec = self._end_time - self._start_time

        return RunResult(
            architecture_name=self.architecture_name,
            task_id=self.task_id,
            success=success,
            total_token_count=self.total_token_count,
            num_llm_calls=self.num_llm_calls,
            execution_time_sec=execution_time_sec,
            tool_call_count=self.tool_call_count,
            tool_call_breakdown=dict(self.tool_call_breakdown),
            input_token_count=self.input_token_count,
            output_token_count=self.output_token_count,
            # tool_token_counts removed
            prompt_token_count=self.prompt_token_count,
            error_log=error_log,
            artifacts=dict(artifacts or {}),
        )

    @staticmethod
    def extract_token_usage(response: Any) -> int:
        """Best-effort extraction of token usage metadata from LangChain responses."""

        if response is None:
            return 0

        # LangChain responses often expose usage through .response_metadata
        metadata = getattr(response, "response_metadata", None) or {}
        usage = metadata.get("token_usage") or metadata.get("usage")
        if isinstance(usage, dict):
            for key in ("total_tokens", "total", "usage"):  # fallbacks
                value = usage.get(key)
                if isinstance(value, int):
                    return value
                if isinstance(value, dict):
                    total = value.get("total_tokens")
                    if isinstance(total, int):
                        return total

        # Response objects from OpenAI may expose usage_metadata directly
        usage_metadata = getattr(response, "usage_metadata", None)
        if isinstance(usage_metadata, dict):
            total = usage_metadata.get("total_tokens")
            if isinstance(total, int):
                return total

        return 0
