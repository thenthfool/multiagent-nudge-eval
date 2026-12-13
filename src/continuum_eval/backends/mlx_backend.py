"""Native Apple Silicon MLX backend + episode-grouped, immutable-candidate LoRA consolidator."""

from __future__ import annotations

import json
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from continuum_eval.backends.base import GenerationResult, LocalBackend
from continuum_eval.checkpoints import CheckpointLedger, PolicyRef, canonical_sha256
from continuum_eval.types import ConsolidationBudget, ConsolidationReport, EpisodeTrajectory

TrainRunner = Callable[[list[str], Path, Path], tuple[int, str]]


class MLXLocalBackend(LocalBackend):
    """In-process Apple Silicon MLX backend via `mlx_lm` with hot-swappable LoRA adapters."""

    backend_name = "mlx"
    supports_lora_reload = True

    def __init__(
        self,
        model_id: str,
        *,
        base_revision: str = "unpinned",
        adapter_path: str | None = None,
        enable_thinking: bool = False,
    ) -> None:
        super().__init__(
            model_id=model_id,
            base_revision=base_revision,
            adapter_path=adapter_path,
        )
        self.enable_thinking = enable_thinking
        self._model: Any = None
        self._tokenizer: Any = None

    def pin_snapshot(self, hub: Path) -> None:
        """Bind generation and LoRA training to the same cached HF commit."""
        import re

        if not re.fullmatch(r"[0-9a-f]{40}", self.base_revision):
            raise ValueError("Controlled MLX runs require a cached 40-character HF commit SHA")
        repo = hub / ("models--" + self.model_id.replace("/", "--"))
        snapshot = repo / "snapshots" / self.base_revision
        if not snapshot.is_dir():
            raise FileNotFoundError(f"Missing pinned MLX snapshot {snapshot}")
        source = str(snapshot.resolve())
        if self.model_source != source:
            if self._model is not None:
                self.unload()
            self.model_source = source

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
        self._model, self._tokenizer = load(self.model_source, **kwargs)

    def load_adapter(self, adapter_path: str | None) -> None:
        """Hot-reload the MLX model only when switching to a different LoRA adapter path."""
        resolved = str(Path(adapter_path).resolve()) if adapter_path is not None else None
        current_resolved = str(Path(self.adapter_path).resolve()) if self.adapter_path is not None else None
        if resolved == current_resolved and self._model is not None:
            return
        super().load_adapter(resolved)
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


def _episode_uid(traj: EpisodeTrajectory) -> str:
    """Stable unique episode identifier used to group examples before train/val/replay splits."""
    return f"{traj.env_name}:{traj.era_id}:ep{traj.episode_index}:seed{traj.seed}:{traj.agent_id}"


def _estimate_example_tokens(example: dict[str, Any]) -> int:
    """Lightweight deterministic token-count estimate (~4 chars/token) for manifest auditing."""
    chars = sum(len(str(m.get("content", ""))) for m in example.get("messages", []))
    return max(1, (chars + 3) // 4)


@dataclass(frozen=True)
class EpisodeChatGroup:
    """All supervised chat examples belonging to a single unique training episode."""

    episode_uid: str
    era_id: str
    seed: int
    score: float
    examples: tuple[dict[str, Any], ...]


@dataclass
class PreparedDataset:
    """Episode-grouped train/val/replay dataset plus a complete auditable replay manifest."""

    train_examples: list[dict[str, Any]]
    val_examples: list[dict[str, Any]]
    new_episode_groups: list[EpisodeChatGroup]
    replay_episode_groups: list[EpisodeChatGroup]
    manifest: dict[str, Any] = field(default_factory=dict)


def group_trajectories_by_episode(
    trajectories: list[EpisodeTrajectory],
    *,
    min_episode_score: float = 0.55,
    require_train_split: bool = True,
) -> list[EpisodeChatGroup]:
    """Convert qualifying trajectories into deduplicated episode-level chat groups."""
    grouped: dict[str, EpisodeChatGroup] = {}
    for traj in trajectories:
        if require_train_split and traj.split != "train":
            continue
        score = float(traj.metrics.get("primary_score", 0.0))
        if score < min_episode_score:
            continue
        examples: list[dict[str, Any]] = []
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
        if not examples:
            continue
        uid = _episode_uid(traj)
        if uid not in grouped:
            grouped[uid] = EpisodeChatGroup(
                episode_uid=uid,
                era_id=traj.era_id,
                seed=traj.seed,
                score=score,
                examples=tuple(examples),
            )
    return list(grouped.values())


def prepare_episode_grouped_dataset(
    recent_trajectories: list[EpisodeTrajectory],
    replay_reservoir: dict[str, list[EpisodeChatGroup]],
    *,
    budget: ConsolidationBudget,
    min_episode_score: float = 0.55,
    replay_ratio: float = 0.35,
    val_episode_fraction: float = 0.20,
    require_train_split: bool = True,
) -> PreparedDataset:
    """Group by episode before splitting train/opt_val and capping replay on unique episodes.

    Guarantees:
    - Only `split == "train"` trajectories enter consolidation when `require_train_split=True`.
    - Zero episode overlap between `train_examples` and `val_examples`.
    - Replay cap (`budget.max_replay_episodes`) is enforced strictly on unique past episodes.
    - Manifest records unique episodes, examples, estimated tokens, and optimizer steps separately.
    """
    new_groups = group_trajectories_by_episode(
        recent_trajectories,
        min_episode_score=min_episode_score,
        require_train_split=require_train_split,
    )
    if not new_groups:
        return PreparedDataset(
            train_examples=[],
            val_examples=[],
            new_episode_groups=[],
            replay_episode_groups=[],
            manifest={
                "unique_new_episodes": 0,
                "unique_train_episodes": 0,
                "unique_val_episodes": 0,
                "unique_replay_episodes": 0,
                "train_examples": 0,
                "val_examples": 0,
                "replay_examples": 0,
                "estimated_train_tokens": 0,
                "estimated_val_tokens": 0,
                "optimizer_steps": 0,
                "train_episode_ids": [],
                "val_episode_ids": [],
                "replay_episode_ids": [],
            },
        )

    current_era_ids = {g.era_id for g in new_groups}
    # Deterministic episode-level split into train vs optimizer validation (zero leakage).
    ordered_new = sorted(new_groups, key=lambda g: g.episode_uid)
    if len(ordered_new) >= 2 and val_episode_fraction > 0.0:
        n_val = max(1, min(len(ordered_new) - 1, int(round(len(ordered_new) * val_episode_fraction))))
        val_groups = ordered_new[-n_val:]
        train_new_groups = ordered_new[:-n_val]
    else:
        val_groups = []
        train_new_groups = ordered_new

    # Stratified round-robin replay selection across prior eras, capped strictly on unique episodes.
    prior_eras = sorted(k for k in replay_reservoir if k not in current_era_ids and replay_reservoir[k])
    per_era_queues = {era: list(reversed(replay_reservoir[era])) for era in prior_eras}
    available_past_episodes = sum(len(q) for q in per_era_queues.values())
    if available_past_episodes > 0 and budget.max_replay_episodes > 0 and replay_ratio > 0.0:
        target_replay_eps = max(1, int(round(len(train_new_groups) * replay_ratio)))
        replay_cap = min(available_past_episodes, int(budget.max_replay_episodes), target_replay_eps)
    else:
        replay_cap = 0

    selected_replay: list[EpisodeChatGroup] = []
    seen_uids = {g.episode_uid for g in ordered_new}
    while len(selected_replay) < replay_cap:
        progressed = False
        for era in prior_eras:
            q = per_era_queues[era]
            while q and q[0].episode_uid in seen_uids:
                q.pop(0)
            if q and len(selected_replay) < replay_cap:
                grp = q.pop(0)
                seen_uids.add(grp.episode_uid)
                selected_replay.append(grp)
                progressed = True
        if not progressed:
            break

    train_examples = [ex for g in train_new_groups for ex in g.examples] + [
        ex for g in selected_replay for ex in g.examples
    ]
    replay_examples = [ex for g in selected_replay for ex in g.examples]
    val_examples = [ex for g in val_groups for ex in g.examples]

    train_tokens = sum(_estimate_example_tokens(ex) for ex in train_examples)
    val_tokens = sum(_estimate_example_tokens(ex) for ex in val_examples)
    optimizer_steps = max(1, int(budget.max_update_steps)) if train_examples and budget.max_update_steps > 0 else 0

    manifest: dict[str, Any] = {
        "unique_new_episodes": len(ordered_new),
        "unique_train_episodes": len(train_new_groups) + len(selected_replay),
        "unique_new_train_episodes": len(train_new_groups),
        "unique_val_episodes": len(val_groups),
        "unique_replay_episodes": len(selected_replay),
        "train_examples": len(train_examples),
        "val_examples": len(val_examples),
        "replay_examples": len(replay_examples),
        "estimated_train_tokens": train_tokens,
        "estimated_val_tokens": val_tokens,
        "optimizer_steps": optimizer_steps,
        "train_episode_ids": [g.episode_uid for g in train_new_groups],
        "val_episode_ids": [g.episode_uid for g in val_groups],
        "replay_episode_ids": [g.episode_uid for g in selected_replay],
    }
    manifest["dataset_sha256"] = canonical_sha256(
        {
            "train_episode_ids": manifest["train_episode_ids"],
            "val_episode_ids": manifest["val_episode_ids"],
            "replay_episode_ids": manifest["replay_episode_ids"],
            "train_examples": train_examples,
            "val_examples": val_examples,
        }
    )

    return PreparedDataset(
        train_examples=train_examples,
        val_examples=val_examples,
        new_episode_groups=ordered_new,
        replay_episode_groups=selected_replay,
        manifest=manifest,
    )


def _default_mlx_train_runner(cmd: list[str], data_dir: Path, candidate_dir: Path) -> tuple[int, str]:
    _ = (data_dir, candidate_dir)
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    return proc.returncode, proc.stderr[-400:]


class MLXLoRAConsolidator:
    """Bounded continual-learning consolidator with episode-grouped replay and immutable candidates.

    Writes every candidate adapter into a fresh directory managed by `CheckpointLedger`.
    When invoked via `stage_candidate(...)`, the incumbent active checkpoint and resident
    backend remain untouched until an external `ConsolidationGate` accepts promotion.
    """

    def __init__(
        self,
        backend: LocalBackend,
        work_dir: str | Path,
        *,
        ledger: CheckpointLedger | None = None,
        min_episode_score: float = 0.55,
        replay_ratio: float = 0.35,
        val_episode_fraction: float = 0.20,
        lora_layers: int = 8,
        learning_rate: float = 1e-4,
        max_reservoir_episodes_per_era: int = 32,
        require_train_split: bool = True,
        train_runner: TrainRunner | None = None,
    ) -> None:
        self.backend = backend
        self.work_dir = Path(work_dir)
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self.ledger = ledger or CheckpointLedger(self.work_dir)
        self.ledger.initialize(backend.active_policy_ref)
        self.min_episode_score = min_episode_score
        self.replay_ratio = replay_ratio
        self.val_episode_fraction = val_episode_fraction
        self.lora_layers = lora_layers
        self.learning_rate = learning_rate
        self.max_reservoir_episodes_per_era = max_reservoir_episodes_per_era
        self.require_train_split = require_train_split
        self.train_runner: TrainRunner = train_runner or _default_mlx_train_runner
        self._replay_episodes: dict[str, list[EpisodeChatGroup]] = {}

    def _update_reservoir(self, new_groups: list[EpisodeChatGroup]) -> None:
        for grp in new_groups:
            era_buf = self._replay_episodes.setdefault(grp.era_id, [])
            if all(existing.episode_uid != grp.episode_uid for existing in era_buf):
                era_buf.append(grp)
            self._replay_episodes[grp.era_id] = era_buf[-self.max_reservoir_episodes_per_era :]

    def stage_candidate(
        self,
        recent_trajectories: list[EpisodeTrajectory],
        budget: ConsolidationBudget,
        *,
        candidate_id: str | None = None,
        parent_ref: PolicyRef | None = None,
    ) -> tuple[PolicyRef | None, ConsolidationReport, dict[str, Any]]:
        """Train a candidate into a fresh directory WITHOUT mutating the active checkpoint."""
        if not recent_trajectories or budget.max_update_steps <= 0:
            return None, ConsolidationReport(), {}

        incumbent = parent_ref or self.ledger.load_active(verify=True)
        prepared = prepare_episode_grouped_dataset(
            recent_trajectories,
            self._replay_episodes,
            budget=budget,
            min_episode_score=self.min_episode_score,
            replay_ratio=self.replay_ratio,
            val_episode_fraction=self.val_episode_fraction,
            require_train_split=self.require_train_split,
        )
        manifest = dict(prepared.manifest)
        if not prepared.train_examples:
            return (
                None,
                ConsolidationReport(notes={"skipped": "no_high_score_examples", "replay_manifest": manifest}),
                manifest,
            )

        cid = candidate_id or self.ledger.next_candidate_id("lora")
        candidate_dir = self.ledger.allocate_candidate_dir(cid)
        data_dir = self.work_dir / "datasets" / cid
        data_dir.mkdir(parents=True, exist_ok=True)
        train_path = data_dir / "train.jsonl"
        valid_path = data_dir / "valid.jsonl"

        with train_path.open("w", encoding="utf-8") as f:
            for ex in prepared.train_examples:
                f.write(json.dumps(ex, sort_keys=True) + "\n")
        # Write strictly disjoint episode-grouped validation set (empty if <2 unique episodes).
        with valid_path.open("w", encoding="utf-8") as f:
            for ex in prepared.val_examples:
                f.write(json.dumps(ex, sort_keys=True) + "\n")
        (data_dir / "manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )

        iters = int(manifest["optimizer_steps"])
        val_batches = min(len(prepared.val_examples), 8) if prepared.val_examples else 0
        cmd = [
            sys.executable,
            "-m",
            "mlx_lm.lora",
            "--model",
            self.backend.model_source,
            "--train",
            "--mask-prompt",
            "--data",
            str(data_dir),
            "--adapter-path",
            str(candidate_dir),
            "--iters",
            str(iters),
            "--batch-size",
            "1",
            "--val-batches",
            str(val_batches),
            "--num-layers",
            str(self.lora_layers),
            "--learning-rate",
            str(self.learning_rate),
            "--seed",
            "0",
        ]
        if incumbent.adapter_path is not None:
            parent_weights = Path(incumbent.adapter_path) / "adapters.safetensors"
            if parent_weights.exists():
                cmd.extend(["--resume-adapter-file", str(parent_weights)])

        try:
            returncode, stderr = self.train_runner(cmd, data_dir, candidate_dir)
        except Exception as exc:
            returncode, stderr = 1, f"{type(exc).__name__}: {exc}"

        if returncode != 0:
            self.ledger.record_train_failure(cid, incumbent, stderr, replay_manifest=manifest)
            return (
                None,
                ConsolidationReport(
                    update_steps_used=0,
                    replay_episodes_used=int(manifest["unique_replay_episodes"]),
                    parameters_updated=False,
                    notes={
                        "error": stderr,
                        "candidate_id": cid,
                        "replay_manifest": manifest,
                    },
                ),
                manifest,
            )

        candidate_ref = self.ledger.register_candidate(
            cid,
            candidate_dir,
            incumbent,
            replay_manifest=manifest,
        )
        # Update reservoir only with verified training episodes after a completed candidate build.
        self._update_reservoir(prepared.new_episode_groups)

        report = ConsolidationReport(
            update_steps_used=iters,
            replay_episodes_used=int(manifest["unique_replay_episodes"]),
            parameters_updated=True,
            notes={
                "candidate_id": cid,
                "candidate_ref": candidate_ref.to_dict(),
                "adapter_path": candidate_ref.adapter_path,
                "train_examples": manifest["train_examples"],
                "val_examples": manifest["val_examples"],
                "replay_manifest": manifest,
            },
        )
        return candidate_ref, report, manifest

    def __call__(
        self,
        recent_trajectories: list[EpisodeTrajectory],
        budget: ConsolidationBudget,
    ) -> ConsolidationReport:
        """Backward-compatible direct call: stages a candidate and activates it immediately."""
        incumbent = self.ledger.load_active(verify=True)
        candidate_ref, report, manifest = self.stage_candidate(
            recent_trajectories, budget, parent_ref=incumbent
        )
        if candidate_ref is None or not report.parameters_updated:
            return report
        promoted = self.ledger.record_promotion_decision(
            parent_ref=incumbent,
            candidate_ref=candidate_ref,
            decision={"accepted": True, "reason": "ungated_direct_call"},
            replay_manifest=manifest,
        )
        self.backend.ensure_policy_ref(promoted)
        return report
