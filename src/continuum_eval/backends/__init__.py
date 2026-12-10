"""Local model backends for MLX, OpenAI-compatible servers, Transformers, and Inkling."""

from continuum_eval.backends.base import GenerationResult, LocalBackend
from continuum_eval.backends.mlx_backend import MLXLocalBackend, MLXLoRAConsolidator
from continuum_eval.backends.openai_compat import OpenAICompatBackend, probe_openai_endpoint
from continuum_eval.backends.registry import (
    MODEL_PRESETS,
    ModelPreset,
    create_backend,
    discover_cached_hf_models,
    discover_local_servers,
)
from continuum_eval.backends.transformers_backend import TransformersLocalBackend

__all__ = [
    "GenerationResult",
    "LocalBackend",
    "MLXLocalBackend",
    "MLXLoRAConsolidator",
    "MODEL_PRESETS",
    "ModelPreset",
    "OpenAICompatBackend",
    "TransformersLocalBackend",
    "create_backend",
    "discover_cached_hf_models",
    "discover_local_servers",
    "probe_openai_endpoint",
]
