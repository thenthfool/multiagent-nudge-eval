"""Base interface for local and self-hosted model backends with pinned PolicyRef switching."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

from continuum_eval.checkpoints import PolicyRef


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

    def __init__(
        self,
        model_id: str,
        *,
        base_revision: str = "unpinned",
        adapter_path: str | None = None,
    ) -> None:
        self.model_id = model_id
        self.model_source = model_id  # Runtime path may differ from the logical policy ID.
        self.base_revision = base_revision
        self.adapter_path: str | None = adapter_path
        self._active_policy_ref: PolicyRef = (
            PolicyRef.from_adapter_dir(
                model_id,
                adapter_path,
                base_revision=base_revision,
                checkpoint_id="init_adapter",
            )
            if adapter_path is not None
            else PolicyRef.base(model_id, base_revision=base_revision)
        )

    @property
    def active_policy_ref(self) -> PolicyRef:
        """Return the immutable PolicyRef currently bound to this backend."""
        return self._active_policy_ref

    def ensure_policy_ref(self, policy_ref: PolicyRef | None) -> None:
        """Verify and activate `policy_ref` before generation so historical probes stay invariant."""
        if policy_ref is None:
            return
        if policy_ref.base_model_id != self.model_id:
            raise ValueError(
                f"PolicyRef base_model_id '{policy_ref.base_model_id}' does not match "
                f"backend model_id '{self.model_id}'."
            )
        policy_ref.verify_integrity()
        if (
            self.adapter_path != policy_ref.adapter_path
            or self._active_policy_ref.adapter_sha256 != policy_ref.adapter_sha256
        ):
            self.load_adapter(policy_ref.adapter_path)
        self._active_policy_ref = policy_ref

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
        if adapter_path is None:
            self._active_policy_ref = PolicyRef.base(self.model_id, base_revision=self.base_revision)
        else:
            self._active_policy_ref = PolicyRef.from_adapter_dir(
                self.model_id,
                adapter_path,
                base_revision=self.base_revision,
                checkpoint_id="loaded_adapter",
            )

    def unload(self) -> None:
        """Release resident model weights / GPU cache after finishing a benchmark."""
        return None
