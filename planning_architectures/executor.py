from __future__ import annotations

import traceback
from dataclasses import dataclass
from typing import Any, Dict, Iterable, Optional

from .metrics import MetricsTracker, RunResult
from .tools.base_tool import BaseTool, ToolResult


@dataclass
class ToolInvocationRecord:
    tool_name: str
    params: Dict[str, Any]
    result: ToolResult


class ToolRegistry:
    """Centralized access point for all tool invocations."""

    def __init__(self, tools: Dict[str, BaseTool]) -> None:
        self._tools = dict(tools)
        self._invocations: list[ToolInvocationRecord] = []
        self._metrics: Optional[MetricsTracker] = None
        self._baseline_counts: Dict[str, int] = {}

    def bind_metrics(self, metrics: MetricsTracker) -> None:
        self._metrics = metrics
        self._baseline_counts = {name: tool.call_count for name, tool in self._tools.items()}
        self._invocations.clear()

    def register(self, name: str, tool: BaseTool) -> None:
        self._tools[name] = tool

    def get(self, name: str) -> BaseTool:
        if name not in self._tools:
            raise KeyError(f"Tool '{name}' is not registered")
        return self._tools[name]

    def invoke(self, name: str, **kwargs: Any) -> ToolResult:
        tool = self.get(name)
        result = tool.invoke(**kwargs)
        self._invocations.append(ToolInvocationRecord(tool_name=name, params=dict(kwargs), result=result))
        if self._metrics is not None:
            self._metrics.record_tool_invocation(name)
        return result

    def collect_usage_counts(self) -> Dict[str, int]:
        counts: Dict[str, int] = {}
        for name, tool in self._tools.items():
            baseline = self._baseline_counts.get(name, 0)
            delta = tool.call_count - baseline
            if delta > 0:
                counts[name] = delta
        return counts

    def collect_invocations(self) -> Iterable[ToolInvocationRecord]:
        return tuple(self._invocations)


class PlanningExecutor:
    """Coordinates strategy execution and metrics finalization."""

    def __init__(
        self,
        *,
        tools: Dict[str, BaseTool],
        metrics_tracker_factory: type[MetricsTracker] = MetricsTracker,
    ) -> None:
        self.metrics_tracker_factory = metrics_tracker_factory
        self.tool_registry = ToolRegistry(tools)

    def run(self, strategy: "BasePlanningStrategy", task: Dict[str, Any]) -> RunResult:
        task_id = str(task.get("id", task.get("task_id", "unknown")))
        metrics = self.metrics_tracker_factory(strategy.architecture_name, task_id)
        metrics.start()
        strategy.bind_metrics(metrics)
        self.tool_registry.bind_metrics(metrics)

        try:
            result = strategy.run(task, self.tool_registry)
            return result
        except Exception as exc:  # pragma: no cover - ensures failure is tracked
            breakdown = self.tool_registry.collect_usage_counts()
            metrics.merge_tool_breakdown(breakdown)
            error_log = traceback.format_exc()
            return metrics.finalize(
                success=False,
                error_log=error_log,
                artifacts={"exception": str(exc)},
            )


from .base import BasePlanningStrategy  # noqa: E402  # avoid circular import at runtime


def create_default_toolset(*, persist_memory_dir: Optional[str] = None) -> Dict[str, BaseTool]:
    """Factory for the default suite of tools used across architectures."""

    from .tools.code_executor import CodeExecutorTool
    from .tools.file_reader import FileReaderTool
    from .tools.memory_retriever import MemoryRetrieverTool
    from .tools.test_runner import TestRunnerTool
    from .tools.topological_planner import TopologicalPlannerTool
    from .tools.tree_search import BeamSearchTool, MonteCarloTreeSearchTool

    tools: Dict[str, BaseTool] = {
        "code_executor": CodeExecutorTool(),
        "test_runner": TestRunnerTool(),
        "file_reader": FileReaderTool(),
        "topological_planner": TopologicalPlannerTool(),
        "beam_search": BeamSearchTool(beam_width=2),
        "mcts": MonteCarloTreeSearchTool(num_simulations=10),
    }

    tools["memory_retriever"] = MemoryRetrieverTool(persist_directory=persist_memory_dir)
    return tools
