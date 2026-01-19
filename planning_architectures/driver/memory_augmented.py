from __future__ import annotations

import json
from typing import List

from .common import run_strategy_driver


def _configure_parser(parser) -> None:
    parser.add_argument(
        "--memory-examples-json",
        default=None,
        help="Inline JSON array of memory examples to preload into the retriever",
    )
    parser.add_argument(
        "--memory-examples-path",
        action="append",
        default=[],
        help="Path to a JSON file supplying memory examples (can be specified multiple times)",
    )


def _before_run(args, executor) -> None:
    if not args.memory_examples_json and not args.memory_examples_path:
        return

    memory_tool = executor.tool_registry.get("memory_retriever")

    examples: List[dict] = []
    for path in args.memory_examples_path:
        content = executor.tool_registry.invoke("file_reader", path=path)
        if not content.success:
            raise RuntimeError(f"Failed to load memory examples from {path}: {content.error}")
        try:
            parsed = json.loads(content.data)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON in memory file {path}: {exc}") from exc
        if isinstance(parsed, list):
            examples.extend(parsed)
        else:
            raise ValueError(f"Memory examples in {path} must be a JSON array")

    if args.memory_examples_json:
        try:
            inline = json.loads(args.memory_examples_json)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON supplied to --memory-examples-json: {exc}") from exc
        if isinstance(inline, list):
            examples.extend(inline)
        else:
            raise ValueError("--memory-examples-json must be a JSON array")

    for idx, example in enumerate(examples):
        if not isinstance(example, dict):
            raise ValueError("Memory examples must be JSON objects")
        doc_id = (
            str(example.get("id") or example.get("doc_id") or example.get("name") or f"memory_{idx}")
        )
        text = example.get("text") or example.get("code") or example.get("content")
        if not text:
            raise ValueError(f"Memory example {doc_id} is missing 'text' content")
        metadata = example.get("metadata")
        if metadata is not None and not isinstance(metadata, dict):
            raise ValueError(f"Metadata for memory example {doc_id} must be an object")
        memory_tool.add_example(doc_id=doc_id, text=str(text), metadata=metadata)


if __name__ == "__main__":
    run_strategy_driver(
        "memory_augmented",
        configure_parser=_configure_parser,
        before_run=_before_run,
    )
