"""Base interface for local and self-hosted model backends."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any


@dataclass
class GenerationResult:
    """Structured output of a single local model generation call."""

    text: str
    latency_s: float
    prompt_tokens: int = 0
    completion_tokens: int = 0
    raw: dict[str, Any] = field(default_factory=dict)


class LocalBackend(ABC):
    """Abstract inference backend supporting MLX, OpenAI-compatible servers, and HF Transformers."""

    backend_name: str = "base"
    supports_lora_reload: bool = False

    def __init__(self, model_id: str) -> None:
        self.model_id = model_id
        self.adapter_path: str | None = None

    @abstractmethod
    def generate(
        self,
        messages: list[dict[str, str]],
        *,
        max_tokens: int = 256,
        temperature: float = 0.0,
    ) -> GenerationResult:
        """Generate one assistant completion from chat messages."""

    def load_adapter(self, adapter_path: str | None) -> None:
        """Optionally hot-reload a LoRA adapter after continual consolidation."""
        self.adapter_path = adapter_path

    def unload(self) -> None:
        """Release resident model weights / GPU cache after finishing a benchmark."""
        return None
