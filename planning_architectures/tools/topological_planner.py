from __future__ import annotations

from collections import deque
from typing import Dict, Iterable, List

from .base_tool import BaseTool, ToolResult


class TopologicalPlannerTool(BaseTool):
    """Deterministic planner that orders tasks via topological sort."""

    def __init__(self, tool_name: str = "topological_planner") -> None:
        super().__init__(tool_name)

    def _run(self, *, graph: Dict[str, Iterable[str]]) -> ToolResult:
        indegree: Dict[str, int] = {node: 0 for node in graph}
        for deps in graph.values():
            for dep in deps:
                indegree[dep] = indegree.get(dep, 0)
        for node, deps in graph.items():
            for dep in deps:
                indegree[dep] += 1

        queue = deque(sorted([node for node, deg in indegree.items() if deg == 0]))
        ordered: List[str] = []

        while queue:
            node = queue.popleft()
            ordered.append(node)
            for dep in graph.get(node, []):
                indegree[dep] -= 1
                if indegree[dep] == 0:
                    queue.append(dep)
            queue = deque(sorted(queue))

        if len(ordered) != len(indegree):
            return ToolResult(success=False, error="Cycle detected in dependency graph")

        return ToolResult(data=ordered, metadata={"ordered_count": len(ordered)})
