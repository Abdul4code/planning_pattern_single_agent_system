from __future__ import annotations

import json
import re
from typing import TYPE_CHECKING, Any, Dict, List

from langchain_core.messages import HumanMessage, SystemMessage

from .base import BasePlanningStrategy

if TYPE_CHECKING:
    from .executor import ToolRegistry
    from .metrics import RunResult


def _extract_json(text: str) -> str:
    """Extract JSON content from a string, handling markdown code blocks."""
    text = text.strip()
    if "```" in text:
        match = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", text)
        if match:
            return match.group(1).strip()
            
    # Fallback: try to find the outermost {}
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        return text[start : end + 1]

    return text


class ExternalPlannerStrategy(BasePlanningStrategy):
    """Uses an external deterministic planner to order task dependencies.
    
    Implements the formalize() and plan() steps per the paper's specification:
    h = formalize(E, g; Θ, P)
    p = plan(E, g, h; Φ)
    """

    def run(self, task: Dict[str, Any], tools: "ToolRegistry") -> "RunResult":
        self._ensure_metrics()
        artifacts: Dict[str, Any] = {}

        with self.strategy_phase("formalizer"):
            # Formalize task into structured domain representation (h = formalize(...))
            formalizer_prompt = (
                "Analyze the programming task and formalize it as a domain representation. "
                "Produce a JSON object with the following structure:\n"
                "{\n"
                "  \"domain\": \"string (name/category)\",\n"
                "  \"objects\": [\"string (entities)\"],\n"
                "  \"initial_state\": \"string\",\n"
                "  \"goal\": \"string\",\n"
                "  \"actions\": [\n"
                "    {\n"
                "      \"id\": \"action_1\",\n"
                "      \"name\": \"string\",\n"
                "      \"preconditions\": \"string\",\n"
                "      \"effects\": \"string\",\n"
                "      \"depends_on\": []\n"
                "    }\n"
                "  ]\n"
                "}\n"
                "Ensure 'actions' is a non-empty list of steps required to solve the problem."
            )
            response = self._call_llm(
                [
                    SystemMessage(content=formalizer_prompt),
                    HumanMessage(content=task.get("prompt", "")),
                ]
            )
            try:
                json_content = _extract_json(response.content)
                formalized_domain = json.loads(json_content)
                steps: List[Dict[str, Any]] = formalized_domain.get("actions", [])
                # Validate formalized representation
                if not isinstance(steps, list) or len(steps) == 0:
                    raise ValueError("Formalized domain must contain 'actions' array")
            except Exception as exc:
                artifacts["formalizer_raw"] = response.content
                error_log = f"Failed to formalize domain: {exc}"
                return self._finalize_run(tools, success=False, error_log=error_log, artifacts=artifacts)

        artifacts["formalized_domain"] = formalized_domain
        artifacts["formalized_plan"] = steps
        
        # Extract dependency graph from formalized domain (Φ module input)
        dependency_graph = {
            step.get("id", f"action_{idx}"): step.get("depends_on", [])
            for idx, step in enumerate(steps)
        }

        with self.strategy_phase("external_planner"):
            # Execute external planner module (Φ) on formalized domain
            # The planner uses the dependency graph to generate a feasible plan
            planner_result = tools.invoke("topological_planner", graph=dependency_graph)
        artifacts["planner_output"] = planner_result.data
        if not planner_result.success:
            return self._finalize_run(
                tools,
                success=False,
                error_log=planner_result.error,
                artifacts=artifacts,
            )

        ordered_ids = planner_result.data or []
        step_lookup = {step.get("id"): step for step in steps}
        code_segments: List[str] = []

        with self.strategy_phase("code_generation"):
            # Generate code for each action in the planned order
            # Using the formalized preconditions and effects to ensure correctness
            generator_prompt = (
                "Generate Python code for the action step, considering:\n"
                "- Preconditions that must be met before execution\n"
                "- Effects/changes this action produces\n"
                "Provide only executable code without explanations."
            )
            for step_id in ordered_ids:
                step = step_lookup.get(step_id)
                if step is None:
                    continue
                response = self._call_llm(
                    [
                        SystemMessage(content=generator_prompt),
                        HumanMessage(content=f"Domain context:\n{json.dumps(formalized_domain, ensure_ascii=False, indent=2)}"),
                        HumanMessage(content=f"Action to execute:\n{json.dumps(step, ensure_ascii=False, indent=2)}"),
                    ]
                )
                code_segments.append(response.content.strip())

        with self.strategy_phase("code_assembly"):
            # Use LLM to robustly assemble the segments
            entry_point = task.get("entry_point", "solution")
            original_prompt = task.get("prompt", "")
            
            assembly_prompt = (
                "You are a code integrator. Assemble the following code segments into a single, cohesive, "
                "and runnable Python script. The segments correspond to logical planning steps.\n"
                "- Resolve any missing imports.\n"
                "- Merge function definitions if they are split across segments.\n"
                "- Ensure the final code is syntactically correct.\n"
                "- Do NOT change the logic of the segments, just stitch them together.\n"
                f"- CRITICAL: The final code MUST define the function `{entry_point}` exactly as specified in the original task.\n"
                "- Ensure the function signature matches the original task prompt exactly.\n"
                "Return ONLY the assembled Python code."
            )
            
            segments_text = ""
            for i, segment in enumerate(code_segments):
                segments_text += f"\n--- Segment {i+1} ---\n{segment}\n"
                
            assembly_response = self._call_llm(
                [
                    SystemMessage(content=assembly_prompt),
                    HumanMessage(content=f"Original Task Prompt:\n{original_prompt}\n\nCode Segments:\n{segments_text}"),
                ]
            )
            final_code = assembly_response.content.strip()
            
            # Simple cleanup if LLM returns markdown blocks
            if "```python" in final_code:
                final_code = final_code.split("```python")[1].split("```")[0].strip()
            elif "```" in final_code:
                final_code = final_code.split("```")[1].split("```")[0].strip()

        artifacts["generated_code"] = final_code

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
