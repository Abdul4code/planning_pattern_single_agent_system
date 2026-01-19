from __future__ import annotations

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


class ReflectionRefinementStrategy(BasePlanningStrategy):
    """Iteratively refines code using reflection on execution failures.
    
    Implements the iterative plan-reflect-refine cycle per the paper's specification:
    p0 = plan(E, g; Θ, P)
    ri = reflect(E, g, pi; Θ, P)
    pi+1 = refine(E, g, pi, ri; Θ, P)
    
    Maintains detailed reflection records to track learning progression.
    """

    max_iterations = 10

    def run(self, task: Dict[str, Any], tools: "ToolRegistry") -> "RunResult":
        self._ensure_metrics()
        artifacts: Dict[str, Any] = {"iterations": []}

        prior_code = task.get("starter_code", "")
        reflection_notes = ""
        reflection_history: List[Dict[str, Any]] = []

        for iteration in range(1, self.max_iterations + 1):
            iteration_record: Dict[str, Any] = {"iteration": iteration}

            with self.strategy_phase(f"generation_{iteration}"):
                # Generate plan (p0 = plan(...) or pi+1 = refine(...))
                generation_prompt = (
                    "Produce a full Python solution for the task. Consider any prior reflection notes"
                    " to improve correctness. Output only executable code."
                )
                generation_messages = [
                    SystemMessage(content=generation_prompt),
                    HumanMessage(content=task.get("prompt", "")),
                ]
                if prior_code:
                    generation_messages.append(HumanMessage(content=f"Previous attempt:\n{prior_code}"))
                if reflection_notes:
                    generation_messages.append(HumanMessage(content=f"Reflection guidance:\n{reflection_notes}"))

                response = self._call_llm(generation_messages)
                candidate_code = _extract_code(response.content)

            iteration_record["generated_code"] = candidate_code

            with self.strategy_phase(f"execution_{iteration}"):
                # Execute the generated plan
                exec_result = tools.invoke("code_executor", code=candidate_code)
            iteration_record["code_execution"] = {
                "stdout": exec_result.stdout,
                "stderr": exec_result.stderr,
                "success": exec_result.success,
            }

            tests_code = task.get("tests")
            tests_path = task.get("tests_path")

            if tests_code is not None or tests_path is not None:
                with self.strategy_phase(f"testing_{iteration}"):
                    test_result = tools.invoke(
                        "test_runner",
                        solution_code=candidate_code,
                        tests_code=tests_code,
                        tests_path=tests_path,
                        entry_point=task.get("entry_point"),
                    )
            else:
                test_result = None

            if test_result is not None:
                iteration_record["test_results"] = {
                    "stdout": test_result.stdout,
                    "stderr": test_result.stderr,
                    "success": test_result.success,
                }
                success = exec_result.success and test_result.success
                failure_reason = test_result.stderr
            else:
                success = exec_result.success
                failure_reason = exec_result.stderr

            artifacts["iterations"].append(iteration_record)

            if success:
                # Plan succeeded
                iteration_record["status"] = "success"
                artifacts["final_code"] = candidate_code
                artifacts["successful_iteration"] = iteration
                return self._finalize_run(
                    tools,
                    success=True,
                    artifacts=artifacts,
                )

            # Plan failed - perform reflection
            iteration_record["status"] = "failure"
            
            with self.strategy_phase(f"reflection_{iteration}"):
                # Reflect on failure (ri = reflect(E, g, pi; Θ, P))
                reflection_prompt = (
                    "You are a reflection module. Analyze the failure and provide concrete, "
                    "actionable guidance to fix the solution. Include:\n"
                    "1. Root cause analysis: What went wrong and why\n"
                    "2. Specific fixes: Concrete steps to address the failures\n"
                    "3. Testing strategy: How to verify the fix works\n"
                )
                reflection_response = self._call_llm(
                    [
                        SystemMessage(content=reflection_prompt),
                        HumanMessage(content=f"Task:\n{task.get('prompt', '')}"),
                        HumanMessage(content=f"Failure reason:\n{failure_reason}"),
                        HumanMessage(content=f"Latest code:\n{candidate_code}"),
                    ]
                )
                reflection_notes = reflection_response.content.strip()
                
            iteration_record["reflection"] = reflection_notes
            reflection_history.append({
                "iteration": iteration,
                "failure_reason": failure_reason,
                "reflection": reflection_notes,
            })

            prior_code = candidate_code

        # Failed to converge within max iterations
        artifacts["reflection_history"] = reflection_history
        return self._finalize_run(
            tools,
            success=False,
            error_log=f"Failed to converge after {self.max_iterations} iterations. Last failure: {failure_reason}",
            artifacts=artifacts,
        )
