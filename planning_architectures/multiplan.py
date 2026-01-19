from __future__ import annotations

import json
from collections import deque
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple

from langchain_core.messages import HumanMessage, SystemMessage

from .base import BasePlanningStrategy

if TYPE_CHECKING:
    from .executor import ToolRegistry
    from .metrics import RunResult


def _extract_code(text: str) -> str:
    """Extract code from markdown code blocks if present."""
    if "```python" in text:
        return text.split("```python")[1].split("```")[0].strip()
    if "```" in text:
        return text.split("```")[1].split("```")[0].strip()
    return text.strip()


class MultiPlanSelectionStrategy(BasePlanningStrategy):
    """Generates multiple candidate solutions and selects the best via tree search.
    
    Implements the plan() and select() steps per the paper's specification:
    P = {p1, p2, ..., pn} = plan(E, g; Θ, P)
    p* = select(E, g, P; Θ, F) where F is a search strategy
    """

    def run(self, task: Dict[str, Any], tools: "ToolRegistry") -> "RunResult":
        self._ensure_metrics()
        artifacts: Dict[str, Any] = {}

        candidates: List[str] = []
        with self.strategy_phase("candidate_generation"):
            # Generate multiple alternative plans (P = plan(...))
            generation_prompt = (
                "Produce a complete Python solution for the provided programming task."
                " Output only executable code."
            )
            for idx in range(3):
                response = self._call_llm(
                    [
                        SystemMessage(content=generation_prompt),
                        HumanMessage(content=f"Task description:\n{task.get('prompt', '')}"),
                        HumanMessage(content=f"Candidate index: {idx + 1}"),
                    ],
                    tool_name="beam_search"
                )
                candidates.append(_extract_code(response.content))

        artifacts["candidate_solutions"] = candidates

        tests_code = task.get("tests")
        tests_path = task.get("tests_path")

        selected_idx: Optional[int] = None
        best_score = float("-inf")
        candidate_evaluations: List[Dict[str, Any]] = []
        raw_execution_results: List[Optional[Any]] = [None] * len(candidates)
        raw_test_results: List[Optional[Any]] = [None] * len(candidates)
        candidate_scores: List[float] = []

        with self.strategy_phase("candidate_evaluation"):
            # Evaluate all candidates before selection
            for idx, candidate_code in enumerate(candidates):
                evaluation: Dict[str, Any] = {
                    "index": idx + 1,
                }

                exec_result = tools.invoke("code_executor", code=candidate_code)
                raw_execution_results[idx] = exec_result
                evaluation["execution"] = {
                    "stdout": exec_result.stdout,
                    "stderr": exec_result.stderr,
                    "success": exec_result.success,
                }

                score = -1.0
                if exec_result.success:
                    score = 0.2

                tests_result = None
                if tests_code is not None or tests_path is not None:
                    if exec_result.success:
                        tests_result = tools.invoke(
                            "test_runner",
                            solution_code=candidate_code,
                            tests_code=tests_code,
                            tests_path=tests_path,
                        )
                        raw_test_results[idx] = tests_result
                        evaluation["tests"] = {
                            "stdout": tests_result.stdout,
                            "stderr": tests_result.stderr,
                            "success": tests_result.success,
                        }
                        if tests_result.success:
                            score = 1.0
                        else:
                            score = 0.0
                else:
                    if exec_result.success:
                        rating_prompt = (
                            "Evaluate the provided Python solution for the coding task. Respond strictly as JSON"
                            " with fields 'score' (float 0-1) and 'rationale'."
                        )
                        rating_response = self._call_llm(
                            [
                                SystemMessage(content=rating_prompt),
                                HumanMessage(content=json.dumps({
                                    "task": task.get("prompt", ""),
                                    "candidate": candidate_code,
                                }, ensure_ascii=False)),
                            ],
                            tool_name="beam_search"
                        )
                        try:
                            rating = json.loads(rating_response.content)
                            score = float(rating.get("score", 0.0))
                            evaluation["rating"] = rating
                        except Exception:
                            score = 0.2
                            evaluation["rating"] = {
                                "score": score,
                                "rationale": "Fallback score due to parsing failure.",
                            }

                evaluation["score"] = score
                candidate_scores.append(score)
                candidate_evaluations.append(evaluation)

        with self.strategy_phase("plan_selection"):
            # Use tree search (F) to select best plan (p* = select(...))
            # Try to use MCTS if available, fall back to beam search
            search_tool = "mcts" if "mcts" in [t for t in dir(tools) if not t.startswith('_')] else "beam_search"
            
            try:
                search_result = tools.invoke(
                    "beam_search",
                    candidates=candidates,
                    scores=candidate_scores,
                )
                if search_result.success:
                    selected_idx = search_result.data
                    artifacts["search_strategy"] = "beam_search"
                    artifacts["search_metadata"] = search_result.metadata
                else:
                    # Fall back to best score selection
                    selected_idx = candidate_scores.index(max(candidate_scores))
                    artifacts["search_strategy"] = "best_score_fallback"
            except Exception:
                # Fall back to best score selection if search tool not available
                selected_idx = candidate_scores.index(max(candidate_scores))
                artifacts["search_strategy"] = "best_score_fallback"

        selection_artifacts = {
            "strategy": artifacts.get("search_strategy", "unknown"),
            "chosen_index": selected_idx + 1,
            "evaluations": candidate_evaluations,
        }
        artifacts["selection"] = selection_artifacts

        selected_code = candidates[selected_idx]
        artifacts["final_code"] = selected_code
        artifacts["selected_code"] = selected_code

        exec_result = raw_execution_results[selected_idx]
        if exec_result is None:
            exec_result = tools.invoke("code_executor", code=selected_code)
        artifacts["code_execution"] = {
            "stdout": exec_result.stdout,
            "stderr": exec_result.stderr,
            "success": exec_result.success,
            "chosen_index": selected_idx + 1,
        }
        if not exec_result.success:
            return self._finalize_run(
                tools,
                success=False,
                error_log=exec_result.error,
                artifacts=artifacts,
            )

        tests_result = raw_test_results[selected_idx]
        if tests_code is None and tests_path is None:
            success = exec_result.success
            error_log = None if success else exec_result.error
            return self._finalize_run(
                tools,
                success=success,
                error_log=error_log,
                artifacts=artifacts,
            )

        if tests_result is None:
            tests_result = tools.invoke(
                "test_runner",
                solution_code=selected_code,
                tests_code=tests_code,
                tests_path=tests_path,
            )

        artifacts["test_results"] = {
            "stdout": tests_result.stdout,
            "stderr": tests_result.stderr,
            "success": tests_result.success,
        }

        success = exec_result.success and tests_result.success
        error_log = None if success else tests_result.error or exec_result.error
        return self._finalize_run(
            tools,
            success=success,
            error_log=error_log,
            artifacts=artifacts,
        )
