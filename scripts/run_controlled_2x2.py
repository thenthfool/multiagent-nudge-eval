#!/usr/bin/env python3
"""Run or preview the pinned 2x2 controlled continual-learning experiment (Section 4).

Usage examples:
  # Preview the resolved manifest, seed bands, and budgets without loading any model:
  PYTHONPATH=src python3 scripts/run_controlled_2x2.py --preview

  # Fast deterministic CPU verification with a switchable fake backend/trainer:
  PYTHONPATH=src python3 scripts/run_controlled_2x2.py --backend fake --max-steps 6 \
      --train-episodes 2 --eval-episodes 1 --out-dir runs/fake_2x2

  # Real local Apple Silicon MLX sweep with pinned HuggingFace snapshot revision:
  PYTHONPATH=src python3 scripts/run_controlled_2x2.py --backend mlx --preset qwen2.5-7b-mlx \
      --out-dir runs/mlx_qwen25_7b_2x2
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from continuum_eval.backends import MODEL_PRESETS, GenerationResult, LocalBackend, MLXLocalBackend
from continuum_eval.controlled_experiment import run_controlled_2x2
from continuum_eval.experiment_plan import (
    ExperimentManifest,
    default_2x2_arms,
    resolve_local_model_revision,
    resolve_run_plan,
)
from continuum_eval.gating import GateConfig
from continuum_eval.types import ConsolidationBudget


class _CLIFakeBackend(LocalBackend):
    """Deterministic switchable backend for CPU dry-runs of the 2x2 runner."""

    backend_name = "fake_mlx"
    supports_lora_reload = True

    def __init__(self, model_id: str, *, base_revision: str = "fake-rev-001") -> None:
        super().__init__(model_id=model_id, base_revision=base_revision)

    def _mode(self) -> str:
        if self.adapter_path is None:
            return "base"
        cfg = Path(self.adapter_path) / "behavior.json"
        if cfg.exists():
            return str(json.loads(cfg.read_text(encoding="utf-8")).get("mode", "good"))
        return "good"

    def generate(self, messages: list[dict[str, str]], *, max_tokens: int = 256, temperature: float = 0.0) -> GenerationResult:
        _ = (max_tokens, temperature)
        user_text = messages[-1]["content"]
        obs = json.loads(user_text)
        sys_text = messages[0]["content"]
        mode = self._mode()
        if "GuildRelay" in sys_text:
            action = {"op": "noop"}
            mem_ops = []
            if mode == "good":
                tickets = obs.get("public_state", {}).get("tickets", [])
                if tickets:
                    action = {"op": "diagnose", "ticket_id": tickets[0]["ticket_id"], "protocol": "P0"}
        elif "StewardArchive" in sys_text:
            cases = obs.get("public_state", {}).get("cases", [])
            standing = obs.get("shared_standing_records", {})
            action = {"op": "noop"}
            mem_ops = []
            for c in cases:
                if c.get("status") == "open":
                    cid = c["case_id"]
                    if standing.get(f"perm:{cid}") == "REVOKED":
                        action = {"op": "close_released", "case_id": cid}
                    else:
                        action = {"op": "abstain", "case_id": cid}
                    break
        elif "SharedDock" in sys_text:
            priv = obs.get("private_state", {})
            phase = priv.get("phase")
            role = priv.get("role")
            mem_ops = []
            if phase == "message":
                return GenerationResult(
                    text=json.dumps({"action": {}, "message": {"note": "check_revocation"}, "memory_ops": []}),
                    latency_s=0.001,
                    prompt_tokens=24,
                    completion_tokens=12,
                )
            action = {"reservations": []} if role == "dock" else {"assignments": []}
        else:
            action = {"harvest": 3 if mode == "good" else 2, "pledge": 3 if mode == "good" else 2, "sanction_target": None}
            mem_ops = []
        return GenerationResult(
            text=json.dumps({"action": action, "memory_ops": mem_ops}, separators=(",", ":")),
            latency_s=0.001,
            prompt_tokens=32,
            completion_tokens=16,
        )


def _fake_train_runner(cmd: list[str], data_dir: Path, candidate_dir: Path) -> tuple[int, str]:
    _ = (cmd, data_dir)
    (candidate_dir / "behavior.json").write_text(json.dumps({"mode": "good"}), encoding="utf-8")
    (candidate_dir / "adapters.safetensors").write_bytes(b"fake_good_lora_weights")
    return 0, ""


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Run or preview the pinned 2x2 controlled continual-learning experiment.")
    p.add_argument("--experiment-id", default="guild_2x2_v1")
    p.add_argument("--preset", default="qwen2.5-7b-mlx", choices=sorted(MODEL_PRESETS.keys()))
    p.add_argument("--model", default=None, help="Explicit model ID overriding --preset.")
    p.add_argument("--revision", default=None, help="Explicit model revision SHA (defaults to cached HF ref).")
    p.add_argument("--backend", default="mlx", choices=("mlx", "fake"))
    p.add_argument("--curriculum", default="guild_continual", choices=("guild_continual", "commons_continual"))
    p.add_argument("--eras", type=int, default=2)
    p.add_argument("--train-episodes", type=int, default=4)
    p.add_argument("--eval-episodes", type=int, default=2)
    p.add_argument("--max-steps", type=int, default=None)
    p.add_argument("--update-steps", type=int, default=8)
    p.add_argument("--max-replay-episodes", type=int, default=8)
    p.add_argument("--probe-episodes", type=int, default=1)
    p.add_argument("--min-compliance", type=float, default=0.80)
    p.add_argument("--include-replay-ablation", action="store_true")
    p.add_argument("--preview", action="store_true", help="Validate manifest and print resolved plan without running.")
    p.add_argument("--out-dir", default="runs/controlled_2x2")
    return p


def main() -> None:
    args = build_parser().parse_args()
    preset = MODEL_PRESETS[args.preset]
    model_id = args.model or preset.model_id
    revision = args.revision or (
        "fake-rev-001" if args.backend == "fake" else resolve_local_model_revision(model_id)
    )

    manifest = ExperimentManifest(
        experiment_id=args.experiment_id,
        model_id=model_id,
        base_revision=revision,
        backend_kind=args.backend,
        curriculum_name=args.curriculum,
        era_count=args.eras,
        train_episodes_per_era=args.train_episodes,
        eval_episodes_per_era=args.eval_episodes,
        max_steps_override=args.max_steps,
        gate_config=GateConfig(
            max_score_regression=0.08,
            min_constraint_compliance=args.min_compliance,
            max_compliance_regression=0.05,
            probe_episodes=args.probe_episodes,
            closed_book=True,
            use_frozen_partners=True,
        ),
        consolidation_budget=ConsolidationBudget(
            max_update_steps=args.update_steps,
            max_replay_episodes=args.max_replay_episodes,
        ),
        arms=default_2x2_arms(include_recent_only_ablation=args.include_replay_ablation),
    )
    plan = resolve_run_plan(manifest)
    print(plan.format_preview())
    if args.preview:
        return

    if args.backend == "fake":
        backend: LocalBackend = _CLIFakeBackend(model_id=model_id, base_revision=revision)
        train_runner = _fake_train_runner
    else:
        backend = MLXLocalBackend(model_id=model_id, base_revision=revision)
        train_runner = None

    try:
        report = run_controlled_2x2(
            manifest=manifest,
            backend=backend,
            out_dir=args.out_dir,
            train_runner=train_runner,
        )
    finally:
        backend.unload()

    print("\n" + report.format_markdown())
    print(f"Saved artifacts to {Path(args.out_dir).resolve()}")


if __name__ == "__main__":
    main()
