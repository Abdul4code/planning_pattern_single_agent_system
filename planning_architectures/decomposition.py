from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any, Dict, List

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


class TaskDecompositionStrategy(BasePlanningStrategy):
    """Supervisor-worker architecture that decomposes tasks into sub-goals.
    
    Implements the decompose() and sub-plan() steps per the paper's specification:
    g0, g1, ..., gn = decompose(E, g; Θ, P)
    pi = (a0^i, a1^i, ..., am^i) = sub-plan(E, gi; Θ, P)
    
    Tracks sequential execution of each sub-task plan.
    """

    def run(self, task: Dict[str, Any], tools: "ToolRegistry") -> "RunResult":
        self._ensure_metrics()
        artifacts: Dict[str, Any] = {}

        with self.strategy_phase("supervisor_decomposition"):
            # Decompose complex task into sub-goals (g0, g1, ..., gn = decompose(...))
            decomposition_prompt = (
                "You are a planning supervisor. Decompose the programming task into a JSON array of"
                " atomic goals. Each element must be an object with fields 'id', 'description', and 'order'."
                " The 'order' field indicates the sequence in which these sub-goals should be addressed."
                " Do not include code."
            )
            response = self._call_llm(
                [
                    SystemMessage(content=decomposition_prompt),
                    HumanMessage(content=task.get("prompt", "")),
                ]
            )
            try:
                subtasks = json.loads(response.content)
                if not isinstance(subtasks, list):
                    raise ValueError("Supervisor output must be a list")
                # Sort subtasks by order if available
                subtasks = sorted(
                    subtasks,
                    key=lambda x: x.get("order", subtasks.index(x))
                )
            except Exception as exc:
                error_log = f"Failed to parse supervisor JSON: {exc}"
                artifacts["raw_supervisor_output"] = response.content
                return self._finalize_run(tools, success=False, error_log=error_log, artifacts=artifacts)

        artifacts["subtasks"] = subtasks
        subplans: List[List[Dict[str, Any]]] = []
        execution_trace: List[Dict[str, Any]] = []

        with self.strategy_phase("subplan_generation"):
            # Generate sub-plans for each sub-goal (pi = sub-plan(E, gi; Θ, P))
            for subtask_idx, subtask in enumerate(subtasks):
                if not isinstance(subtask, dict):
                    subplans.append([])
                    continue
                
                planning_prompt = (
                    "Break the subtask into a sequential JSON array of action objects. Each action must have"
                    " 'step' (integer order), 'objective' (what to achieve), 'guidance' (instruction), "
                    "and 'preconditions' (what must be true before executing this action)."
                    " Do not emit code, only planning metadata."
                )
                planner_response = self._call_llm(
                    [
                        SystemMessage(content=planning_prompt),
                        HumanMessage(content=json.dumps(subtask, ensure_ascii=False)),
                    ]
                )
                try:
                    plan_steps = json.loads(planner_response.content)
                    if not isinstance(plan_steps, list):
                        raise ValueError("Sub-plan must be a list of steps")
                except Exception:
                    subplans.append([])
                    continue

                normalized_steps: List[Dict[str, Any]] = []
                for idx, step in enumerate(plan_steps, start=1):
                    if isinstance(step, dict):
                        normalized_steps.append(
                            {
                                "step": int(step.get("step", idx)),
                                "objective": step.get("objective", ""),
                                "guidance": step.get("guidance", ""),
                                "preconditions": step.get("preconditions", []),
                            }
                        )
                subplans.append(normalized_steps)

        artifacts["subplans"] = subplans
        code_fragments: List[str] = []

        with self.strategy_phase("worker_generation"):
            # Generate code for each sub-plan and track sequential execution
            for subtask_idx, (subtask, plan) in enumerate(zip(subtasks, subplans)):
                if not isinstance(subtask, dict):
                    continue
                
                description = subtask.get("description", "")
                worker_prompt = (
                    "Generate a Python code fragment that addresses the subtask by executing the provided action"
                    " plan sequentially. Ensure the code is modular and can be executed independently."
                    " Only output runnable Python code."
                )
                worker_response = self._call_llm(
                    [
                        SystemMessage(content=worker_prompt),
                        HumanMessage(content=f"Subtask {subtask_idx + 1}: {description}"),
                        HumanMessage(content=f"Action plan:\n{json.dumps(plan, ensure_ascii=False, indent=2)}"),
                    ]
                )
                code_fragment = _extract_code(worker_response.content)
                code_fragments.append(code_fragment)
                
                # Track execution of each sub-task code
                execution_trace.append({
                    "subtask_id": subtask.get("id", f"subtask_{subtask_idx}"),
                    "subtask_index": subtask_idx + 1,
                    "subtask_description": description,
                    "action_plan": plan,
                    "code_fragment": code_fragment,
                })

        with self.strategy_phase("code_assembly"):
            # Use LLM to robustly assemble the fragments
            entry_point = task.get("entry_point", "solution")
            original_prompt = task.get("prompt", "")

            assembly_prompt = (
                "You are a code integrator. Assemble the following code fragments into a single, cohesive, "
                "and runnable Python script. The fragments correspond to sequential steps in a task.\n"
                "- Resolve any missing imports.\n"
                "- Merge function definitions if they are split across fragments.\n"
                "- Ensure the final code is syntactically correct.\n"
                "- Do NOT change the logic of the fragments, just stitch them together.\n"
                f"- CRITICAL: The final code MUST define the function `{entry_point}` exactly as specified in the original task.\n"
                "- Ensure the function signature matches the original task prompt exactly.\n"
                "Return ONLY the assembled Python code."
            )
            
            fragments_text = ""
            for i, fragment in enumerate(code_fragments):
                fragments_text += f"\n--- Fragment {i+1} ---\n{fragment}\n"
                
            assembly_response = self._call_llm(
                [
                    SystemMessage(content=assembly_prompt),
                    HumanMessage(content=f"Original Task Prompt:\n{original_prompt}\n\nCode Fragments:\n{fragments_text}"),
                ]
            )
            final_code = _extract_code(assembly_response.content)

        artifacts["generated_code"] = final_code
        artifacts["execution_trace"] = execution_trace

        with self.strategy_phase("code_execution"):
            exec_result = tools.invoke("code_executor", code=final_code)
        artifacts["code_execution"] = {
            "stdout": exec_result.stdout,
            "stderr": exec_result.stderr,
            "success": exec_result.success,
        }
        if not exec_result.success:
            return self._finalize_run(
                tools,
                success=False,
                error_log=exec_result.error,
                artifacts=artifacts,
            )

        tests_code = task.get("tests")
        tests_path = task.get("tests_path")
        if tests_code is None and tests_path is None:
            return self._finalize_run(
                tools,
                success=True,
                artifacts=artifacts,
            )

        with self.strategy_phase("test_execution"):
            test_result = tools.invoke(
                "test_runner",
                solution_code=final_code,
                tests_code=tests_code,
                tests_path=tests_path,
            )
        artifacts["test_results"] = {
            "stdout": test_result.stdout,
            "stderr": test_result.stderr,
            "success": test_result.success,
        }

        success = exec_result.success and test_result.success
        error_log = None if success else test_result.error or exec_result.error
        return self._finalize_run(
            tools,
            success=success,
            error_log=error_log,
            artifacts=artifacts,
        )
