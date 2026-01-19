from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Optional

from langchain_core.language_models import BaseChatModel


@dataclass
class LLMConfig:
    provider: str
    model_name: str
    temperature: float = 0.0
    request_timeout: Optional[float] = None
    extra: Dict[str, Any] = field(default_factory=dict)

    def build(self) -> BaseChatModel:
        provider = self.provider.lower()
        if provider == "openai":
            from langchain_openai import ChatOpenAI

            return ChatOpenAI(
                model=self.model_name,
                temperature=self.temperature,
                request_timeout=self.request_timeout,
                **self.extra,
            )
        if provider == "ollama":
            from langchain_ollama import ChatOllama

            return ChatOllama(
                model=self.model_name,
                temperature=self.temperature,
                **self.extra,
            )
        if provider == "huggingface":
            from langchain_community.chat_models import ChatHuggingFace

            return ChatHuggingFace(
                model=self.model_name,
                temperature=self.temperature,
                **self.extra,
            )
        if provider == "groq":
            from langchain_groq import ChatGroq

            return ChatGroq(
                model=self.model_name,
                temperature=self.temperature,
                **self.extra,
            )
        raise ValueError(f"Unsupported LLM provider: {self.provider}")


@dataclass
class ExperimentConfig:
    llm_config: LLMConfig
    architecture_name: str
    persist_memory_dir: Optional[str] = None

    def create_llm(self) -> BaseChatModel:
        return self.llm_config.build()
