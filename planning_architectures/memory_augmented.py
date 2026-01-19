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


class MemoryAugmentedStrategy(BasePlanningStrategy):
    """Augments prompts with retrieved exemplars before code generation.
    
    Implements the retrieve() and plan() steps per the paper's specification:
    m = retrieve(E, g; M) where M represents the memory module
    p = plan(E, g, m; Θ, P) using retrieved knowledge
    
    Retrieves multiple types of memory:
    - Commonsense knowledge: general problem-solving patterns
    - Domain-specific knowledge: patterns for specific programming areas
    - Past experiences: solutions to similar problems
    - Code examples: working implementations
    - Antipatterns: mistakes to avoid
    """

    def run(self, task: Dict[str, Any], tools: "ToolRegistry") -> "RunResult":
        self._ensure_metrics()
        artifacts: Dict[str, Any] = {}

        retrieved_examples: List[Dict[str, Any]] = []
        with self.strategy_phase("memory_retrieval"):
            # Retrieve from multiple memory sources (m = retrieve(E, g; M))
            all_memory_types = [
                "commonsense",
                "domain_specific",
                "past_experience",
                "examples",
                "antipatterns",
            ]
            
            retriever_result = tools.invoke(
                "memory_retriever",
                query=task.get("prompt", ""),
                top_k=2,  # 2 examples per memory type
                memory_types=all_memory_types,
            )
        
        if retriever_result.success and retriever_result.data:
            retrieved_examples = retriever_result.data
        
        artifacts["retrieved_memories"] = retrieved_examples
        artifacts["memory_retrieval_metadata"] = retriever_result.metadata if retriever_result.success else {}

        # Organize memories by type for better context
        memories_by_type: Dict[str, List[Dict[str, Any]]] = {}
        for example in retrieved_examples:
            memory_type = example.get("memory_type", "unknown")
            if memory_type not in memories_by_type:
                memories_by_type[memory_type] = []
            memories_by_type[memory_type].append(example)

        # Build comprehensive memory context
        memory_context_parts = []
        
        if memories_by_type.get("commonsense"):
            memory_context_parts.append(
                "## Commonsense Knowledge:\n"
                + "\n".join(f"- {m['text']}" for m in memories_by_type["commonsense"][:2])
            )
        
        if memories_by_type.get("domain_specific"):
            memory_context_parts.append(
                "## Domain-Specific Knowledge:\n"
                + "\n".join(f"- {m['text']}" for m in memories_by_type["domain_specific"][:2])
            )
        
        if memories_by_type.get("examples"):
            memory_context_parts.append(
                "## Code Examples:\n"
                + "\n".join(f"```python\n{m['text']}\n```" for m in memories_by_type["examples"][:2])
            )
        
        if memories_by_type.get("antipatterns"):
            memory_context_parts.append(
                "## Patterns to Avoid:\n"
                + "\n".join(f"- {m['text']}" for m in memories_by_type["antipatterns"][:2])
            )
        
        memory_context = "\n\n".join(memory_context_parts)

        with self.strategy_phase("code_generation"):
            # Generate code using memory-augmented planning (p = plan(E, g, m; Θ, P))
            generation_prompt = (
                "Using the provided memory context (commonsense knowledge, domain patterns, "
                "examples, and pitfalls to avoid), craft a correct and efficient Python solution."
                " Output only executable code."
            )
            messages = [
                SystemMessage(content=generation_prompt),
                HumanMessage(content=task.get("prompt", "")),
            ]
            if memory_context:
                messages.append(HumanMessage(content=f"Memory Context:\n{memory_context}"))
            
            response = self._call_llm(messages)
            generated_code = _extract_code(response.content)

        artifacts["generated_code"] = generated_code

        with self.strategy_phase("code_execution"):
            exec_result = tools.invoke("code_executor", code=generated_code)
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
                solution_code=generated_code,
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
