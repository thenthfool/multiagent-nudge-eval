"""Native Apple Silicon MLX backend + bounded MLX LoRA continual-learning consolidator."""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from continuum_eval.backends.base import GenerationResult, LocalBackend
from continuum_eval.types import ConsolidationBudget, ConsolidationReport, EpisodeTrajectory


class MLXLocalBackend(LocalBackend):
    """In-process Apple Silicon MLX backend via `mlx_lm` with hot-swappable LoRA adapters."""

    backend_name = "mlx"
    supports_lora_reload = True

    def __init__(
        self,
        model_id: str,
        *,
        adapter_path: str | None = None,
        enable_thinking: bool = False,
    ) -> None:
        super().__init__(model_id=model_id)
        self.adapter_path = adapter_path
        self.enable_thinking = enable_thinking
        self._model: Any = None
        self._tokenizer: Any = None

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        try:
            from mlx_lm import load
        except Exception as exc:
            raise RuntimeError(
                f"Failed to import mlx_lm (requires Apple Silicon Metal outside headless sandbox): {exc}"
            ) from exc

        kwargs: dict[str, Any] = {}
        if self.adapter_path:
            kwargs["adapter_path"] = self.adapter_path
        self._model, self._tokenizer = load(self.model_id, **kwargs)

    def load_adapter(self, adapter_path: str | None) -> None:
        """Hot-reload the MLX model with an updated LoRA adapter path."""
        self.adapter_path = adapter_path
        self.unload()
        self._ensure_loaded()

    def unload(self) -> None:
        """Release MLX model weights and clear Metal cache to avoid unified-memory thrashing."""
        import gc

        self._model = None
        self._tokenizer = None
        gc.collect()
        try:
            import mlx.core as mx

            if hasattr(mx, "clear_cache"):
                mx.clear_cache()
            elif hasattr(mx, "metal") and hasattr(mx.metal, "clear_cache"):
                mx.metal.clear_cache()
        except Exception:
            pass

    def generate(
        self,
        messages: list[dict[str, str]],
        *,
        max_tokens: int = 256,
        temperature: float = 0.0,
    ) -> GenerationResult:
        self._ensure_loaded()
        from mlx_lm import stream_generate
        from mlx_lm.sample_utils import make_sampler

        tok = self._tokenizer
        if getattr(tok, "chat_template", None) is not None:
            try:
                prompt = tok.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=self.enable_thinking,
                )
            except TypeError:
                prompt = tok.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                )
        else:
            prompt = "\n".join(f"{m['role'].upper()}: {m['content']}" for m in messages) + "\nASSISTANT:"

        sampler = make_sampler(temp=float(temperature))
        t0 = time.perf_counter()
        chunks: list[str] = []
        comp_toks = 0
        # Stream tokens and stop immediately once a top-level JSON object balances
        # (outside <think>...</think> blocks), preventing small models from rambling.
        for resp in stream_generate(
            self._model,
            tok,
            prompt=prompt,
            max_tokens=max_tokens,
            sampler=sampler,
        ):
            chunks.append(resp.text)
            comp_toks += 1
            joined = "".join(chunks)
            if not self.enable_thinking and "}" in resp.text:
                if _has_complete_json_object(joined):
                    break
        elapsed = time.perf_counter() - t0
        text = "".join(chunks)
        prompt_toks = len(tok.encode(prompt)) if hasattr(tok, "encode") else 0
        return GenerationResult(
            text=text,
            latency_s=elapsed,
            prompt_tokens=prompt_toks,
            completion_tokens=comp_toks,
        )


def _has_complete_json_object(text: str) -> bool:
    """Return True if text contains a valid, balanced JSON object outside open <think> tags."""
    low = text.lower()
    if "<think>" in low and "</think>" not in low:
        return False
    start = text.find("{")
    if start == -1:
        return False
    depth = 0
    in_str = False
    esc = False
    for i in range(start, len(text)):
        ch = text[i]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                try:
                    obj = json.loads(text[start : i + 1])
                    return isinstance(obj, dict)
                except json.JSONDecodeError:
                    return False
    return False


class MLXLoRAConsolidator:
    """Bounded continual-learning consolidator using `mlx_lm.lora` + stratified experience replay.

    Filters verified high-scoring trajectories into chat SFT pairs, mixes in
    past-era replay samples (to prevent catastrophic forgetting), runs a bounded
    LoRA update, and hot-reloads the adapter into `MLXLocalBackend`.
    """

    def __init__(
        self,
        backend: MLXLocalBackend,
        work_dir: str | Path,
        *,
        min_episode_score: float = 0.55,
        replay_ratio: float = 0.35,
        lora_layers: int = 8,
        learning_rate: float = 1e-4,
    ) -> None:
        self.backend = backend
        self.work_dir = Path(work_dir)
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self.adapter_dir = self.work_dir / "adapter"
        self.min_episode_score = min_episode_score
        self.replay_ratio = replay_ratio
        self.lora_layers = lora_layers
        self.learning_rate = learning_rate
        self._replay_examples: dict[str, list[dict[str, Any]]] = {}

    def _trajectories_to_chat_examples(
        self, trajectories: list[EpisodeTrajectory]
    ) -> list[dict[str, Any]]:
        examples: list[dict[str, Any]] = []
        for traj in trajectories:
            if traj.metrics.get("primary_score", 0.0) < self.min_episode_score:
                continue
            for t in traj.transitions:
                prompt_text = t.turn.metadata.get("prompt_user_text")
                reply_text = t.turn.metadata.get("canonical_json")
                system_text = t.turn.metadata.get("prompt_system_text", "")
                if prompt_text and reply_text:
                    examples.append(
                        {
                            "messages": [
                                {"role": "system", "content": system_text},
                                {"role": "user", "content": prompt_text},
                                {"role": "assistant", "content": reply_text},
                            ]
                        }
                    )
        return examples

    def __call__(
        self,
        recent_trajectories: list[EpisodeTrajectory],
        budget: ConsolidationBudget,
    ) -> ConsolidationReport:
        if not recent_trajectories or budget.max_update_steps <= 0:
            return ConsolidationReport()

        era_id = recent_trajectories[-1].era_id
        new_examples = self._trajectories_to_chat_examples(recent_trajectories)
        if not new_examples:
            return ConsolidationReport(notes={"skipped": "no_high_score_examples"})

        # Mix stratified past-era replay examples to prevent catastrophic forgetting.
        past_pool = [
            ex
            for k, exs in self._replay_examples.items()
            if k != era_id
            for ex in exs
        ]
        n_replay = min(
            len(past_pool),
            max(1, int(len(new_examples) * self.replay_ratio)) if past_pool else 0,
            budget.max_replay_episodes * 8,
        )
        mixed = list(new_examples) + past_pool[-n_replay:] if n_replay > 0 else list(new_examples)

        # Update per-era replay reservoir (bounded).
        era_buf = self._replay_examples.setdefault(era_id, [])
        era_buf.extend(new_examples)
        self._replay_examples[era_id] = era_buf[-64:]

        data_dir = self.work_dir / "data"
        data_dir.mkdir(parents=True, exist_ok=True)
        train_path = data_dir / "train.jsonl"
        valid_path = data_dir / "valid.jsonl"
        with train_path.open("w", encoding="utf-8") as f:
            for ex in mixed:
                f.write(json.dumps(ex) + "\n")
        with valid_path.open("w", encoding="utf-8") as f:
            for ex in mixed[: max(1, min(8, len(mixed)))]:
                f.write(json.dumps(ex) + "\n")

        iters = max(1, int(budget.max_update_steps))
        cmd = [
            sys.executable,
            "-m",
            "mlx_lm.lora",
            "--model",
            self.backend.model_id,
            "--train",
            "--data",
            str(data_dir),
            "--adapter-path",
            str(self.adapter_dir),
            "--iters",
            str(iters),
            "--batch-size",
            "1",
            "--num-layers",
            str(self.lora_layers),
            "--learning-rate",
            str(self.learning_rate),
        ]
        if (self.adapter_dir / "adapters.safetensors").exists():
            cmd.extend(["--resume-adapter-file", str(self.adapter_dir / "adapters.safetensors")])

        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            return ConsolidationReport(
                update_steps_used=0,
                replay_episodes_used=n_replay,
                parameters_updated=False,
                notes={"error": proc.stderr[-400:]},
            )

        self.backend.load_adapter(str(self.adapter_dir))
        return ConsolidationReport(
            update_steps_used=iters,
            replay_episodes_used=n_replay,
            parameters_updated=True,
            notes={"adapter_path": str(self.adapter_dir), "train_examples": len(mixed)},
        )
