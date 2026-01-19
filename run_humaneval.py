
import argparse
import json
import logging
import os
import sys
import csv
from pathlib import Path
from typing import Dict, Any

# Configure logging to suppress detailed debug info from agents
logging.basicConfig(level=logging.INFO)


from human_eval.data import read_problems, write_jsonl
from human_eval.execution import check_correctness

from planning_architectures.registry import create_strategy
from planning_architectures.executor import create_default_toolset, ToolRegistry
from planning_architectures.metrics import MetricsTracker
from planning_architectures.config import ExperimentConfig, LLMConfig

def extract_code_block(text: str) -> str:
    """Extract code from markdown code blocks if present."""
    if "```python" in text:
        return text.split("```python")[1].split("```")[0].strip()
    if "```" in text:
        return text.split("```")[1].split("```")[0].strip()
    return text.strip()

def strip_prompt(code: str, prompt: str) -> str:
    """Attempt to strip the prompt from the beginning of the code."""
    code = code.strip()
    prompt = prompt.strip()
    
    if code.startswith(prompt):
        return code[len(prompt):].strip()
        
    # Heuristic: check if the first line of code matches first line of prompt
    prompt_lines = prompt.splitlines()
    if not prompt_lines:
        return code
        
    if prompt_lines[0] in code:
        # If we find the signature, we might want to cut from there.
        # But for now, let's keep it simple.
        pass
        
    return code

def setup_llm(provider: str, model_name: str, temperature: float = 0.2):
    config = LLMConfig(provider=provider, model_name=model_name, temperature=temperature)
    return config.build()


def process_single_task(
    task_id: str, 
    problem: Dict[str, Any], 
    architecture: str, 
    llm,
    use_hints: bool = True,
    memory_dir: str = None
) -> Dict[str, Any]:
    # 1. Setup Strategy and Tools
    strategy = create_strategy(architecture, llm)
    metrics = MetricsTracker(architecture_name=architecture, task_id=task_id)
    strategy.bind_metrics(metrics)
    # The strategies expect a ToolRegistry object, but create_default_toolset returns Dict[str, BaseTool].
    # We must wrap it in a ToolRegistry.
    tools_dict = create_default_toolset(persist_memory_dir=memory_dir)
    tool_registry = ToolRegistry(tools_dict)
    
    # 2. Prepare Task
    # HumanEval prompt is usually a function signature + docstring.
    # We ask the agent to "write the complete function".
    
    prompt = problem["prompt"]
    entry_point = problem["entry_point"]
    
    user_instructions = (
        f"You are an expert Python programmer.\n"
        f"Write the complete function `{entry_point}` based on the following signature and docstring.\n"
        f"Your code must be valid, runnable Python.\n"
        f"\n{prompt}\n"
    )
    # Count prompt tokens (simple whitespace split)
    prompt_token_count = len(user_instructions.split())
    metrics.record_prompt_tokens(prompt_token_count)
    
    task_input = {
        "prompt": user_instructions,
        "entry_point": entry_point,
    }
    
    if use_hints and "test" in problem:
        # Optimization: Pass the tests so the agent can verify.
        task_input["tests"] = problem["test"]
        
    # 3. Run
    metrics.start()
    finalized = False
    try:
        result = strategy.run(task_input, tool_registry)

        # 4. Extract Solution
        code = ""
        artifacts = result.artifacts
        if "final_code" in artifacts:
            code = artifacts["final_code"]
        elif "generated_code" in artifacts:
            code = artifacts["generated_code"]
        elif "solution" in artifacts:
            code = artifacts["solution"]
        elif "iterations" in artifacts and len(artifacts["iterations"]) > 0:
            last_iter = artifacts["iterations"][-1]
            if "generated_code" in last_iter:
                code = last_iter["generated_code"]
        # Clean up code
        code = extract_code_block(code)
        completion = strip_prompt(code, prompt)

        if not completion:
            print(f"WARNING: Empty completion for {task_id}")
            if not result.success:
                print(f"  Strategy failed: {result.error_log}")
            else:
                print(f"  Strategy succeeded but code artifacts missing. Keys: {artifacts.keys()}")

        # Finalize metrics only if not already finalized
        if not metrics._finalized:
            run_stats = metrics.finalize(
                success=result.success,
                error_log=result.error_log,
                artifacts=result.artifacts
            )
            finalized = True
        else:
            # Should not happen, but fallback to partial metrics
            run_stats = metrics

        return {
            "task_id": task_id,
            "completion": completion,
            "architecture_name": run_stats.architecture_name,
            "success": run_stats.success if finalized else False,
            "total_token_count": run_stats.total_token_count,
            "input_token_count": getattr(run_stats, 'input_token_count', None),
            "output_token_count": getattr(run_stats, 'output_token_count', None),
            "prompt_token_count": getattr(run_stats, 'prompt_token_count', None),
            "num_llm_calls": run_stats.num_llm_calls,
            "execution_time_sec": getattr(run_stats, 'execution_time_sec', 0.0),
            "tool_call_count": run_stats.tool_call_count,
            "tool_call_breakdown": run_stats.tool_call_breakdown,
            "error_log": getattr(run_stats, 'error_log', None),
            "artifacts": getattr(run_stats, 'artifacts', {})
        }

    except Exception as e:
        print(f"Error executing task {task_id}: {e}")
        import traceback
        traceback.print_exc()
        # Only stop/finalize if not already finalized
        if not metrics._finalized:
            try:
                metrics.stop()
            except Exception:
                pass
        return {
            "task_id": task_id,
            "completion": "",
            "success": False,
            "error_log": str(e),
            "total_token_count": metrics.total_token_count, # Partial metrics
            "num_llm_calls": metrics.num_llm_calls,
            "tool_call_count": metrics.tool_call_count,
            "tool_call_breakdown": metrics.tool_call_breakdown,
            "artifacts": {}
        }

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--architecture", required=True, help="Agent architecture to use (e.g., reflection_refinement)")
    parser.add_argument("--model", default="gpt-4o-mini", help="LLM model name")
    parser.add_argument("--provider", default="openai", help="LLM provider")
    parser.add_argument("--limit", type=int, default=None, help="Limit number of tasks")
    parser.add_argument("--output", default="samples.jsonl", help="Output file")
    parser.add_argument("--memory-dir", default=None, help="Directory for persistent memory storage")
    
    args = parser.parse_args()
    
    # Setup LLM
    try:
        llm = setup_llm(args.provider, args.model)
    except Exception as e:
        print(f"Failed to setup LLM: {e}")
        sys.exit(1)
        
    # Load Problems
    print(f"Loading HumanEval problems...")
    problems = read_problems()
    task_ids = list(problems.keys())
    if args.limit:
        task_ids = task_ids[:args.limit]
        
    print(f"Running {args.architecture} on {len(task_ids)} tasks...")
    
    # Ensure results directory exists
    results_dir = Path("results")
    results_dir.mkdir(exist_ok=True)
    csv_file = results_dir / f"{args.architecture}_result.csv"
    
    samples = []
    metrics_list = []
    
    # Define CSV headers
    csv_headers = [
        "architecture_name", "task_id", "total_token_count", 
        "input_token_count", "output_token_count", "prompt_token_count",
        "num_llm_calls", "execution_time_sec", "tool_call_count", 
        "tool_call_breakdown", "error_log", "artifacts", "passed", "result"
    ]
    
    # Write header if file doesn't exist (though we overestimate overwriting here usually, 
    # but let's just write fresh for a new run or handle append mode if needed. 
    # For simplicity, we overwrite or start fresh).
    
    for i, task_id in enumerate(task_ids):
        print(f"[{i+1}/{len(task_ids)}] Processing {task_id}...")
        task_result = process_single_task(
            task_id, 
            problems[task_id], 
            args.architecture, 
            llm, 
            memory_dir=args.memory_dir
        )

        # 1. Save minimal sample for HumanEval evaluation
        sample = {
            "task_id": task_result["task_id"],
            "completion": task_result["completion"]
        }
        samples.append(sample)

        # 2. Evaluate pass/fail immediately
        eval_result = check_correctness(problems[task_id], task_result["completion"], timeout=3.0)
        # Add pass/fail to metrics
        metric_row = {k: task_result.get(k) for k in csv_headers}
        metric_row["tool_call_breakdown"] = json.dumps(metric_row["tool_call_breakdown"])
        metric_row["artifacts"] = json.dumps(metric_row["artifacts"])
        metric_row["passed"] = eval_result.get("passed")
        metric_row["result"] = eval_result.get("result")
        metrics_list.append(metric_row)

        # Incremental save
        if i % 10 == 0:
            write_jsonl(args.output, samples)

            # Save CSV
            with open(csv_file, 'w', newline='', encoding='utf-8') as f:
                writer = csv.DictWriter(f, fieldnames=csv_headers)
                writer.writeheader()
                writer.writerows(metrics_list)

    # Final save
    write_jsonl(args.output, samples)
    
    # Final CSV save
    with open(csv_file, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=csv_headers)
        writer.writeheader()
        writer.writerows(metrics_list)
        
    print(f"Done. Samples saved to {args.output}")
    print(f"Metrics saved to {csv_file}")

if __name__ == "__main__":
    main()
