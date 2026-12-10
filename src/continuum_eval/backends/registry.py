"""Local model preset registry and auto-discovery for MLX, Ollama, llama.cpp, and Inkling."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from continuum_eval.backends.base import LocalBackend
from continuum_eval.backends.mlx_backend import MLXLocalBackend
from continuum_eval.backends.openai_compat import OpenAICompatBackend, probe_openai_endpoint
from continuum_eval.backends.transformers_backend import TransformersLocalBackend


@dataclass(frozen=True)
class ModelPreset:
    """Named local model preset for reproducible benchmarking."""

    preset_id: str
    backend: str  # "mlx" | "openai_compat" | "transformers"
    model_id: str
    base_url: str | None = None
    notes: str = ""


MODEL_PRESETS: dict[str, ModelPreset] = {
    # Locally popular Apple Silicon MLX models
    "qwen2.5-1.5b-mlx": ModelPreset(
        "qwen2.5-1.5b-mlx",
        "mlx",
        "mlx-community/Qwen2.5-1.5B-Instruct-4bit",
        notes="Fast 1.5B 4-bit MLX baseline for rapid iteration.",
    ),
    "qwen2.5-7b-mlx": ModelPreset(
        "qwen2.5-7b-mlx",
        "mlx",
        "mlx-community/Qwen2.5-7B-Instruct-4bit",
        notes="Strong 7B 4-bit MLX baseline.",
    ),
    "qwen3.5-9b-mlx": ModelPreset(
        "qwen3.5-9b-mlx",
        "mlx",
        "mlx-community/Qwen3.5-9B-MLX-4bit",
        notes="Qwen 3.5 9B 4-bit MLX reasoning model.",
    ),
    "llama3-8b-mlx": ModelPreset(
        "llama3-8b-mlx",
        "mlx",
        "mlx-community/Meta-Llama-3-8B-Instruct-4bit",
        notes="Llama 3 8B 4-bit MLX baseline.",
    ),
    "gemma2-9b-mlx": ModelPreset(
        "gemma2-9b-mlx",
        "mlx",
        "mlx-community/gemma-2-9b-it-4bit",
        notes="Gemma 2 9B 4-bit MLX baseline.",
    ),
    "gemma2-27b-mlx": ModelPreset(
        "gemma2-27b-mlx",
        "mlx",
        "mlx-community/gemma-2-27b-it-4bit",
        notes="Gemma 2 27B 4-bit MLX baseline.",
    ),
    "mixtral-8x7b-mlx": ModelPreset(
        "mixtral-8x7b-mlx",
        "mlx",
        "mlx-community/Mixtral-8x7B-Instruct-v0.1-4bit",
        notes="Mixtral 8x7B MoE 4-bit MLX baseline.",
    ),
    # Thinking Machines Lab — Inkling family
    "inkling-2-mini-mlx": ModelPreset(
        "inkling-2-mini-mlx",
        "mlx",
        "mlx-community/Inkling-2-Mini-4bit",
        notes="Inkling 2 Mini (26.4B MoE / 3.4B active, looped layers) via mlx-lm with inkling2_loop support.",
    ),
    "inkling-2-mini-server": ModelPreset(
        "inkling-2-mini-server",
        "openai_compat",
        "mlx-community/Inkling-2-Mini-4bit",
        base_url="http://127.0.0.1:8080/v1",
        notes="Inkling 2 Mini served over local OpenAI-compatible server (mlx_lm.server, llama-server, or inkling2-mlx).",
    ),
    "inkling-2-mini-ollama": ModelPreset(
        "inkling-2-mini-ollama",
        "openai_compat",
        "inkling-2-mini",
        base_url="http://127.0.0.1:11434/v1",
        notes="Inkling 2 Mini via local Ollama (`ollama run inkling-2-mini`).",
    ),
    "inkling-2-mini-lmstudio": ModelPreset(
        "inkling-2-mini-lmstudio",
        "openai_compat",
        "inkling-2-mini",
        base_url="http://127.0.0.1:1234/v1",
        notes="Inkling 2 Mini via local LM Studio server.",
    ),
    "inkling-2-mini-hf": ModelPreset(
        "inkling-2-mini-hf",
        "transformers",
        "thinkingmachines/Inkling-2-Mini",
        notes="Official Inkling 2 Mini checkpoint via HuggingFace Transformers.",
    ),
    "qwen2.5-1.5b-hf": ModelPreset(
        "qwen2.5-1.5b-hf",
        "transformers",
        "Qwen/Qwen2.5-1.5B-Instruct",
        notes="Qwen2.5 1.5B via PyTorch/Transformers.",
    ),
}


def discover_cached_hf_models(cache_dir: str | Path | None = None) -> list[dict[str, str]]:
    """Scan local HuggingFace hub cache for downloaded models."""
    hub = Path(cache_dir) if cache_dir else Path.home() / ".cache" / "huggingface" / "hub"
    if not hub.exists():
        return []
    found: list[dict[str, str]] = []
    for entry in sorted(hub.iterdir()):
        if not entry.is_dir() or not entry.name.startswith("models--"):
            continue
        model_id = entry.name[len("models--") :].replace("--", "/", 1)
        kind = "mlx" if ("mlx" in model_id.lower()) else "transformers"
        found.append({"model_id": model_id, "recommended_backend": kind, "path": str(entry)})
    return found


def discover_local_servers() -> list[dict[str, Any]]:
    """Probe standard local OpenAI-compatible ports (mlx_lm.server, Ollama, LM Studio)."""
    endpoints = [
        ("mlx_lm / llama-server", "http://127.0.0.1:8080/v1"),
        ("ollama", "http://127.0.0.1:11434/v1"),
        ("lmstudio", "http://127.0.0.1:1234/v1"),
        ("vllm", "http://127.0.0.1:8000/v1"),
    ]
    results = []
    for label, url in endpoints:
        info = probe_openai_endpoint(url, timeout_s=0.8)
        info["label"] = label
        results.append(info)
    return results


def create_backend(
    model_or_preset: str,
    *,
    backend: str | None = None,
    base_url: str | None = None,
    api_key: str = "local",
    adapter_path: str | None = None,
    enable_thinking: bool = False,
) -> LocalBackend:
    """Instantiate a LocalBackend from a preset name or explicit (backend, model_id)."""
    if model_or_preset in MODEL_PRESETS:
        preset = MODEL_PRESETS[model_or_preset]
        resolved_backend = backend or preset.backend
        model_id = preset.model_id
        resolved_url = base_url or preset.base_url or "http://127.0.0.1:8080/v1"
    else:
        resolved_backend = backend or ("mlx" if "mlx" in model_or_preset.lower() else "openai_compat")
        model_id = model_or_preset
        resolved_url = base_url or "http://127.0.0.1:8080/v1"

    if resolved_backend == "mlx":
        return MLXLocalBackend(
            model_id=model_id,
            adapter_path=adapter_path,
            enable_thinking=enable_thinking,
        )
    if resolved_backend == "openai_compat":
        return OpenAICompatBackend(
            model_id=model_id,
            base_url=resolved_url,
            api_key=api_key,
        )
    if resolved_backend == "transformers":
        return TransformersLocalBackend(model_id=model_id)
    raise ValueError(
        f"Unknown backend '{resolved_backend}'. Choose from: mlx, openai_compat, transformers."
    )
