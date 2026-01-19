from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from typing import Any, Callable, Optional

from ..config import ExperimentConfig, LLMConfig
from ..executor import PlanningExecutor, create_default_toolset
from ..registry import create_strategy

ParserHook = Callable[[argparse.ArgumentParser], None]
SetupHook = Callable[[argparse.Namespace, PlanningExecutor], None]


def _load_text_via_tool(executor: PlanningExecutor, path: str) -> str:
    result = executor.tool_registry.invoke("file_reader", path=path)
    if not result.success:
        raise RuntimeError(f"Failed to read file via tool: {path} ({result.error})")
    if not isinstance(result.data, str):
        raise TypeError("File reader tool returned non-text payload")
    return result.data


def _parse_llm_extra(raw: Optional[str]) -> dict[str, Any]:
    if not raw:
        return {}
    try:
        extra = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON for --llm-extra: {exc}") from exc
    if not isinstance(extra, dict):
        raise ValueError("--llm-extra must decode to a JSON object")
    return extra


def _build_parser(architecture_name: str, configure: Optional[ParserHook]) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            f"Run the {architecture_name} planning strategy against a single benchmark task."
            " Provide code prompts/tests via inline text or file paths."
        )
    )
    parser.add_argument("--task-id", default="task", help="Identifier for the benchmark task")
    parser.add_argument("--prompt", default=None, help="Inline task prompt text")
    parser.add_argument("--prompt-path", default=None, help="Path to file containing the task prompt")
    parser.add_argument("--tests-code", default=None, help="Inline unit test code to validate the solution")
    parser.add_argument("--tests-code-path", default=None, help="Path to a file containing unit tests")
    parser.add_argument(
        "--tests-path",
        default=None,
        help="Path to a directory or file with tests to run via the test runner tool",
    )
    parser.add_argument(
        "--persist-memory-dir",
        default="./chroma_store",
        help="Directory for ChromaDB persistence (used by memory-augmented strategy)",
    )
    parser.add_argument("--provider", default="openai", help="LLM provider key (openai, ollama, huggingface)")
    parser.add_argument("--model", default="gpt-4o-mini", help="Model name for the selected provider")
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.2,
        help="Sampling temperature for the chat model",
    )
    parser.add_argument(
        "--llm-extra",
        default=None,
        help="Additional JSON-encoded kwargs forwarded to the LangChain chat model constructor",
    )
    parser.add_argument(
        "--silent",
        action="store_true",
        help="Suppress detailed artifacts in the final JSON output (metrics only)",
    )
    if configure is not None:
        configure(parser)
    return parser


def run_strategy_driver(
    architecture_name: str,
    *,
    configure_parser: Optional[ParserHook] = None,
    before_run: Optional[SetupHook] = None,
) -> None:
    parser = _build_parser(architecture_name, configure_parser)
    args = parser.parse_args()

    try:
        extra_kwargs = _parse_llm_extra(args.llm_extra)
    except ValueError as exc:
        parser.error(str(exc))
        return  # pragma: no cover - parser.error raises SystemExit

    if not args.prompt and not args.prompt_path:
        parser.error("Either --prompt or --prompt-path must be provided")

    if args.tests_code and args.tests_code_path:
        parser.error("Provide tests via --tests-code or --tests-code-path, not both")

    experiment = ExperimentConfig(
        llm_config=LLMConfig(
            provider=args.provider,
            model_name=args.model,
            temperature=args.temperature,
            extra=extra_kwargs,
        ),
        architecture_name=architecture_name,
        persist_memory_dir=args.persist_memory_dir,
    )

    llm = experiment.create_llm()
    strategy = create_strategy(architecture_name, llm)
    executor = PlanningExecutor(tools=create_default_toolset(persist_memory_dir=args.persist_memory_dir))

    if before_run is not None:
        before_run(args, executor)

    prompt_text = args.prompt or ""
    if args.prompt_path:
        prompt_text = _load_text_via_tool(executor, args.prompt_path)

    tests_code = args.tests_code or None
    if args.tests_code_path:
        tests_code = _load_text_via_tool(executor, args.tests_code_path)

    task: dict[str, Any] = {
        "id": args.task_id,
        "prompt": prompt_text,
    }
    if tests_code:
        task["tests"] = tests_code
    if args.tests_path:
        task["tests_path"] = args.tests_path

    result = executor.run(strategy, task)
    payload = asdict(result)
    if args.silent:
        payload.pop("artifacts", None)

    print(json.dumps(payload, indent=2, ensure_ascii=False))