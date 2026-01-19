from __future__ import annotations

from typing import Dict, Type

from langchain_core.language_models import BaseChatModel

from .base import BasePlanningStrategy
from .decomposition import TaskDecompositionStrategy
from .external_planner import ExternalPlannerStrategy
from .memory_augmented import MemoryAugmentedStrategy
from .multiplan import MultiPlanSelectionStrategy
from .refinement import ReflectionRefinementStrategy


STRATEGY_REGISTRY: Dict[str, Type[BasePlanningStrategy]] = {
    "task_decomposition": TaskDecompositionStrategy,
    "multi_plan_selection": MultiPlanSelectionStrategy,
    "external_planner": ExternalPlannerStrategy,
    "reflection_refinement": ReflectionRefinementStrategy,
    "memory_augmented": MemoryAugmentedStrategy,
}


def create_strategy(architecture_name: str, llm: BaseChatModel) -> BasePlanningStrategy:
    key = architecture_name.lower()
    if key not in STRATEGY_REGISTRY:
        raise KeyError(f"Unknown architecture: {architecture_name}")
    strategy_cls = STRATEGY_REGISTRY[key]
    return strategy_cls(llm=llm, architecture_name=architecture_name)
