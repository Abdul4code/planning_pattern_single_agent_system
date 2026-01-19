from __future__ import annotations

import json
from abc import ABC, abstractmethod
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any, Dict, Iterable, Optional, Sequence

from langchain_core.messages import BaseMessage, HumanMessage
from langchain_core.language_models import BaseChatModel

from .metrics import MetricsTracker, RunResult

if TYPE_CHECKING:
    from .executor import ToolRegistry


class StrategyExecutionError(Exception):
    """Raised when a planning strategy fails during execution."""


class BasePlanningStrategy(ABC):
    """Base class for planning strategies with shared LLM and metrics handling."""

    def __init__(self, llm: BaseChatModel, architecture_name: str) -> None:
        self.llm = llm
        self.architecture_name = architecture_name
        self.metrics: Optional[MetricsTracker] = None

    def bind_metrics(self, metrics: MetricsTracker) -> None:
        self.metrics = metrics

    def _ensure_metrics(self) -> MetricsTracker:
        if self.metrics is None:
            raise RuntimeError("MetricsTracker not bound to strategy")
        return self.metrics

    def _finalize_run(
        self,
        tools: "ToolRegistry",
        *,
        success: bool,
        error_log: Optional[str] = None,
        artifacts: Optional[Dict[str, Any]] = None,
    ) -> RunResult:
        metrics = self._ensure_metrics()
        metrics.merge_tool_breakdown(tools.collect_usage_counts())
        return metrics.finalize(success=success, error_log=error_log, artifacts=artifacts)

    def _call_llm(
        self,
        messages: Sequence[BaseMessage | Dict[str, str] | str],
        tool_name: Optional[str] = None,
        **kwargs: Any,
    ) -> BaseMessage:
        metrics = self._ensure_metrics()
        normalized_messages = list(self._normalize_messages(messages))
        # Estimate input tokens (prompt length)
        input_tokens = sum(len(str(m.content).split()) for m in normalized_messages if hasattr(m, 'content'))
        response = self.llm.invoke(normalized_messages, **kwargs)
        token_count = MetricsTracker.extract_token_usage(response)
        # Estimate output tokens (response length)
        output_tokens = len(str(getattr(response, 'content', '')).split())
        metrics.record_llm_tokens(token_count, input_tokens=input_tokens, output_tokens=output_tokens, tool_name=tool_name)
        return response

    @staticmethod
    def _normalize_messages(
        messages: Sequence[BaseMessage | Dict[str, str] | str],
    ) -> Iterable[BaseMessage]:
        for message in messages:
            if isinstance(message, BaseMessage):
                yield message
            elif isinstance(message, str):
                yield HumanMessage(content=message)
            elif isinstance(message, dict):
                role = message.get("role", "human")
                content = message.get("content", "")
                if role == "human":
                    yield HumanMessage(content=content)
                else:
                    yield HumanMessage(content=json.dumps(message))
            else:
                raise TypeError(f"Unsupported message type: {type(message)!r}")

    @contextmanager
    def strategy_phase(self, label: str) -> Iterable[None]:
        """Context manager that can be expanded for granular tracing."""

        try:
            yield
        except Exception as exc:  # pragma: no cover - defensive logging hook
            raise StrategyExecutionError(f"Phase '{label}' failed: {exc}") from exc

    @abstractmethod
    def run(self, task: Dict[str, Any], tools: "ToolRegistry") -> RunResult:
        """Execute the planning algorithm for the provided task."""
