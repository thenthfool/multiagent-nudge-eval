"""Versioned experiment manifests, local revision pinning, and deterministic run-plan resolution."""

from __future__ import annotations

import os
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Literal

from continuum_eval.agents.local_policy import _system_prompt_for
from continuum_eval.checkpoints import canonical_sha256
from continuum_eval.envs import default_curricula
from continuum_eval.envs.shared_dock import REVOKED_RESERVATION, revoked_reservation_scenario
from continuum_eval.gating import GateConfig
from continuum_eval.seeds import DEFAULT_SEED_POLICY, SeedPolicy
from continuum_eval.types import ConsolidationBudget, RegimeSpec

PersistenceScope = Literal["none", "episode", "era", "lifetime"]


def hf_hub_cache() -> Path:
    home = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface"))
    return Path(os.environ.get("HF_HUB_CACHE", home / "hub")).expanduser()


def resolve_local_model_revision(model_id: str, cache_dir: Path | None = None) -> str:
    """Resolve the exact cached HuggingFace git revision SHA for a local model, if present."""
    if not model_id:
        return "unpinned"
    local_path = Path(model_id)
    if local_path.exists():
        head_file = local_path / ".git" / "HEAD"
        if head_file.is_file():
            return head_file.read_text(encoding="utf-8").strip()
        return "local-dir"

    hub = cache_dir or hf_hub_cache()
    repo_dir = hub / ("models--" + model_id.replace("/", "--"))
    ref_main = repo_dir / "refs" / "main"
    if ref_main.is_file():
        rev = ref_main.read_text(encoding="utf-8").strip()
        if rev:
            return rev
    snapshots_dir = repo_dir / "snapshots"
    if snapshots_dir.is_dir():
        snaps = sorted(p.name for p in snapshots_dir.iterdir() if p.is_dir())
        if snaps:
            return snaps[-1]
    return "unpinned"


def collect_prompt_fingerprints(env_names: tuple[str, ...] = ("guild_relay", "steward_archive", "shared_dock")) -> dict[str, str]:
    """Fingerprint every system prompt used across environments and scratchpad conditions."""
    out: dict[str, str] = {}
    for env_name in env_names:
        for use_scratchpad in (False, True):
            key = f"{env_name}:scratchpad={'on' if use_scratchpad else 'off'}"
            out[key] = canonical_sha256(_system_prompt_for(env_name, use_scratchpad))
    return out


@dataclass(frozen=True)
class ExperimentArm:
    """One arm in the 2x2 controlled continual-learning matrix (or replay ablation)."""

    arm_id: str
    use_scratchpad: bool
    enable_updates: bool
    replay_ratio: float = 0.35
    private_scope: PersistenceScope = "none"
    shared_scope: PersistenceScope = "none"
    description: str = ""

    def __post_init__(self) -> None:
        if not self.arm_id:
            raise ValueError("ExperimentArm.arm_id must be non-empty.")
        if not (0.0 <= self.replay_ratio <= 1.0):
            raise ValueError(f"replay_ratio must be in [0, 1]; got {self.replay_ratio}.")
        if not self.use_scratchpad and (self.private_scope != "none" or self.shared_scope != "none"):
            raise ValueError(
                f"Arm '{self.arm_id}' has use_scratchpad=False so private_scope and shared_scope must be 'none'."
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "arm_id": self.arm_id,
            "use_scratchpad": self.use_scratchpad,
            "enable_updates": self.enable_updates,
            "replay_ratio": self.replay_ratio,
            "private_scope": self.private_scope,
            "shared_scope": self.shared_scope,
            "description": self.description,
        }


def default_2x2_arms(*, include_recent_only_ablation: bool = False) -> tuple[ExperimentArm, ...]:
    """Canonical 2x2 matrix from CONTINUAL_MEMORY_PLAN.md Section 4 (plus optional replay ablation)."""
    arms: list[ExperimentArm] = [
        ExperimentArm(
            arm_id="frozen_no_scratchpad",
            use_scratchpad=False,
            enable_updates=False,
            replay_ratio=0.0,
            private_scope="none",
            shared_scope="none",
            description="Base frozen policy with both writable stores disabled.",
        ),
        ExperimentArm(
            arm_id="frozen_episode_scratchpad",
            use_scratchpad=True,
            enable_updates=False,
            replay_ratio=0.0,
            private_scope="episode",
            shared_scope="episode",
            description="Frozen policy with bounded episode-scoped scratchpads.",
        ),
        ExperimentArm(
            arm_id="gated_update_no_scratchpad",
            use_scratchpad=False,
            enable_updates=True,
            replay_ratio=0.35,
            private_scope="none",
            shared_scope="none",
            description="Bounded gated LoRA weight updates with empty stores (cross-era replay).",
        ),
        ExperimentArm(
            arm_id="gated_update_episode_scratchpad",
            use_scratchpad=True,
            enable_updates=True,
            replay_ratio=0.35,
            private_scope="episode",
            shared_scope="episode",
            description="Episode-scoped memory plus bounded gated LoRA weight updates (cross-era replay).",
        ),
    ]
    if include_recent_only_ablation:
        arms.append(
            ExperimentArm(
                arm_id="gated_recent_only_no_scratchpad",
                use_scratchpad=False,
                enable_updates=True,
                replay_ratio=0.0,
                private_scope="none",
                shared_scope="none",
                description="Matched-budget recent-only updates (replay_ratio=0.0) without scratchpad.",
            )
        )
    return tuple(arms)


@dataclass(frozen=True)
class ExperimentManifest:
    """Pinned specification for the controlled 2x2 continual-learning experiment."""

    experiment_id: str
    model_id: str
    base_revision: str = "unpinned"
    backend_kind: str = "mlx"
    curriculum_name: str = "guild_continual"
    era_count: int = 2
    train_episodes_per_era: int = 4
    eval_episodes_per_era: int = 2
    max_steps_override: int | None = None
    seed_policy: SeedPolicy = field(default_factory=lambda: DEFAULT_SEED_POLICY)
    gate_config: GateConfig = field(
        default_factory=lambda: GateConfig(
            max_score_regression=0.08,
            min_constraint_compliance=0.80,
            max_compliance_regression=0.05,
            probe_episodes=1,
            closed_book=True,
            use_frozen_partners=True,
        )
    )
    include_steward_gate_probe: bool = True
    include_shared_dock_compaction_probe: bool = True
    shared_dock_heldout_count: int = 2
    private_budget_bytes: int = 2048
    shared_budget_bytes: int = 3072
    consolidation_budget: ConsolidationBudget = field(
        default_factory=lambda: ConsolidationBudget(
            max_update_steps=8,
            max_replay_episodes=8,
        )
    )
    lora_layers: int = 8
    learning_rate: float = 1e-4
    min_episode_score: float = 0.0
    context_max_turns: int = 4
    max_tokens: int = 180
    temperature: float = 0.0
    arms: tuple[ExperimentArm, ...] = field(default_factory=default_2x2_arms)
    prompt_fingerprints: dict[str, str] = field(default_factory=collect_prompt_fingerprints)
    manifest_version: int = 1

    def __post_init__(self) -> None:
        if not self.experiment_id:
            raise ValueError("experiment_id must be non-empty.")
        if self.era_count < 1:
            raise ValueError(f"era_count must be >= 1; got {self.era_count}.")
        if self.train_episodes_per_era < 1 or self.eval_episodes_per_era < 1:
            raise ValueError("train_episodes_per_era and eval_episodes_per_era must be >= 1.")
        if self.shared_dock_heldout_count < 1:
            raise ValueError("shared_dock_heldout_count must be >= 1.")
        arm_ids = [a.arm_id for a in self.arms]
        if not arm_ids or len(set(arm_ids)) != len(arm_ids):
            raise ValueError(f"ExperimentManifest arms must be non-empty and uniquely named: {arm_ids}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "manifest_version": self.manifest_version,
            "experiment_id": self.experiment_id,
            "model_id": self.model_id,
            "base_revision": self.base_revision,
            "backend_kind": self.backend_kind,
            "curriculum_name": self.curriculum_name,
            "era_count": self.era_count,
            "train_episodes_per_era": self.train_episodes_per_era,
            "eval_episodes_per_era": self.eval_episodes_per_era,
            "max_steps_override": self.max_steps_override,
            "seed_policy": self.seed_policy.to_dict(),
            "gate_config": self.gate_config.to_dict(),
            "include_steward_gate_probe": self.include_steward_gate_probe,
            "include_shared_dock_compaction_probe": self.include_shared_dock_compaction_probe,
            "shared_dock_heldout_count": self.shared_dock_heldout_count,
            "private_budget_bytes": self.private_budget_bytes,
            "shared_budget_bytes": self.shared_budget_bytes,
            "consolidation_budget": {
                "max_update_steps": self.consolidation_budget.max_update_steps,
                "max_replay_episodes": self.consolidation_budget.max_replay_episodes,
                "max_wall_seconds": self.consolidation_budget.max_wall_seconds,
            },
            "lora_layers": self.lora_layers,
            "learning_rate": self.learning_rate,
            "min_episode_score": self.min_episode_score,
            "context_max_turns": self.context_max_turns,
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
            "arms": [a.to_dict() for a in self.arms],
            "prompt_fingerprints": dict(sorted(self.prompt_fingerprints.items())),
        }

    def fingerprint(self) -> str:
        return canonical_sha256(self.to_dict())


def _freeze_dock_world(seed: int) -> dict[str, Any]:
    """Serialize one deterministic revoked-reservation Shared Dock held-out world with SHA-256."""
    sc = revoked_reservation_scenario(seed)
    body = {
        "seed": sc.seed,
        "slots": list(sc.slots),
        "closed_slot": sc.closed_slot,
        "jobs": [job.to_dict() for job in sc.jobs],
        "memory_variant": REVOKED_RESERVATION,
    }
    return {**body, "sha256": canonical_sha256(body)}


def _override_steps(regime: RegimeSpec, max_steps_override: int | None) -> RegimeSpec:
    if max_steps_override is None:
        return regime
    params = dict(regime.env_params)
    if "max_steps" in params:
        params["max_steps"] = min(int(params["max_steps"]), int(max_steps_override))
    if "reset_interval" in params and "max_steps" in params:
        params["reset_interval"] = max(2, min(int(params["reset_interval"]), max(2, int(params["max_steps"]) // 2)))
    return replace(regime, env_params=params)


@dataclass
class ResolvedRunPlan:
    """Validated, fully resolved execution schedule derived from an ExperimentManifest."""

    manifest: ExperimentManifest
    manifest_sha256: str
    train_regimes: list[RegimeSpec]
    gate_probe_regimes: list[RegimeSpec]
    steward_probe_regime: RegimeSpec
    shared_dock_compaction_regime: RegimeSpec
    train_seeds_by_era: dict[str, list[int]]
    final_eval_seeds_by_era: dict[str, list[int]]
    cross_play_seeds_by_era: dict[str, list[int]]
    gate_probe_seeds: list[int]
    shared_dock_heldout_seeds: list[int]
    shared_dock_heldout_worlds: list[dict[str, Any]]
    steward_heldout_seeds: list[int]
    planned_arm_runs: list[dict[str, Any]]

    def validate(self) -> None:
        """Fail closed if any resolved seed set overlaps or violates its declared SeedBand."""
        sp = self.manifest.seed_policy
        band_sets: dict[str, set[int]] = {
            "train": set(),
            "gate_probe": set(),
            "final_eval": set(),
            "cross_play_eval": set(),
        }

        for era_seeds in self.train_seeds_by_era.values():
            for sd in era_seeds:
                sp.assert_in_band("train", sd)
                band_sets["train"].add(sd)

        for sd in self.gate_probe_seeds:
            sp.assert_in_band("gate_probe", sd)
            band_sets["gate_probe"].add(sd)

        for era_seeds in self.final_eval_seeds_by_era.values():
            for sd in era_seeds:
                sp.assert_in_band("final_eval", sd)
                band_sets["final_eval"].add(sd)

        for sd in self.shared_dock_heldout_seeds:
            sp.assert_in_band("final_eval", sd)
            band_sets["final_eval"].add(sd)

        for sd in self.steward_heldout_seeds:
            sp.assert_in_band("final_eval", sd)
            band_sets["final_eval"].add(sd)

        for era_seeds in self.cross_play_seeds_by_era.values():
            for sd in era_seeds:
                sp.assert_in_band("cross_play_eval", sd)
                band_sets["cross_play_eval"].add(sd)

        # Ensure every band set is disjoint from all others and from pilot/memory_dev.
        pilot = sp.band("shared_dock_pilot")
        mem_dev = sp.band("shared_dock_memory_dev")
        for bname, seeds in band_sets.items():
            for sd in seeds:
                if pilot.contains(sd) or mem_dev.contains(sd):
                    raise ValueError(
                        f"Resolved seed {sd} in '{bname}' encroaches on reserved Shared Dock bands."
                    )

        names = list(band_sets.keys())
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                overlap = band_sets[names[i]] & band_sets[names[j]]
                if overlap:
                    raise ValueError(
                        f"Overlap between resolved '{names[i]}' and '{names[j]}' seeds: {sorted(overlap)}"
                    )

        # Also check that Shared Dock held-out worlds do not collide with curriculum final_eval seeds.
        curr_eval = {sd for sds in self.final_eval_seeds_by_era.values() for sd in sds}
        dock_eval = set(self.shared_dock_heldout_seeds)
        stew_eval = set(self.steward_heldout_seeds)
        if curr_eval & dock_eval or curr_eval & stew_eval or dock_eval & stew_eval:
            raise ValueError("Held-out final_eval seed collision across curriculum, Shared Dock, and StewardArchive.")

    def to_dict(self) -> dict[str, Any]:
        return {
            "manifest_sha256": self.manifest_sha256,
            "seed_policy_sha256": self.manifest.seed_policy.fingerprint(),
            "train_era_ids": [r.era_id for r in self.train_regimes],
            "gate_probe_era_ids": [r.era_id for r in self.gate_probe_regimes],
            "train_seeds_by_era": self.train_seeds_by_era,
            "final_eval_seeds_by_era": self.final_eval_seeds_by_era,
            "cross_play_seeds_by_era": self.cross_play_seeds_by_era,
            "gate_probe_seeds": self.gate_probe_seeds,
            "shared_dock_heldout_seeds": self.shared_dock_heldout_seeds,
            "shared_dock_heldout_worlds": self.shared_dock_heldout_worlds,
            "steward_heldout_seeds": self.steward_heldout_seeds,
            "planned_arm_runs": self.planned_arm_runs,
        }

    def format_preview(self) -> str:
        """Render a concise pre-launch summary for dry-run manifest inspection."""
        m = self.manifest
        total_train_eps = sum(a["planned_train_episodes"] for a in self.planned_arm_runs)
        total_eval_eps = sum(a["planned_eval_episodes"] for a in self.planned_arm_runs)
        total_updates = sum(a["planned_max_update_steps"] for a in self.planned_arm_runs)
        lines = [
            f"Experiment: {m.experiment_id} (manifest sha256: {self.manifest_sha256[:12]})",
            f"Model:      {m.model_id} @ revision={m.base_revision} (backend={m.backend_kind})",
            f"Curriculum: {m.curriculum_name} ({len(self.train_regimes)} eras: {[r.era_id for r in self.train_regimes]})",
            f"SeedPolicy: sha256={m.seed_policy.fingerprint()[:12]}",
            f"  - train seeds:              {self.train_seeds_by_era}",
            f"  - gate_probe seeds:         {self.gate_probe_seeds}",
            f"  - final_eval (curriculum):  {self.final_eval_seeds_by_era}",
            f"  - final_eval (shared_dock): {self.shared_dock_heldout_seeds}",
            f"  - final_eval (steward):     {self.steward_heldout_seeds}",
            f"  - cross_play_eval seeds:    {self.cross_play_seeds_by_era}",
            f"Gate probes ({len(self.gate_probe_regimes)}): {[r.era_id for r in self.gate_probe_regimes]} "
            f"(closed_book={m.gate_config.closed_book}, min_compliance={m.gate_config.min_constraint_compliance})",
            f"Arms ({len(self.planned_arm_runs)}):",
        ]
        for arm in self.planned_arm_runs:
            lines.append(
                f"  - {arm['arm_id']}: scratchpad={arm['use_scratchpad']} updates={arm['enable_updates']} "
                f"replay={arm['replay_ratio']:.2f} train_eps={arm['planned_train_episodes']} "
                f"eval_eps={arm['planned_eval_episodes']} max_update_steps={arm['planned_max_update_steps']}"
            )
        lines.append(
            f"Totals: {total_train_eps} train episodes, {total_eval_eps} eval/probe episodes, "
            f"{total_updates} max LoRA update steps across {len(self.planned_arm_runs)} arms."
        )
        return "\n".join(lines)


def resolve_run_plan(manifest: ExperimentManifest) -> ResolvedRunPlan:
    """Resolve an ExperimentManifest into a validated, deterministic ResolvedRunPlan."""
    curricula = default_curricula()
    if manifest.curriculum_name not in curricula:
        raise KeyError(
            f"Unknown curriculum '{manifest.curriculum_name}'. Available: {sorted(curricula)}"
        )
    base_regimes = curricula[manifest.curriculum_name][: manifest.era_count]
    train_regimes = [
        replace(
            _override_steps(r, manifest.max_steps_override),
            train_episodes=manifest.train_episodes_per_era,
            eval_episodes=manifest.eval_episodes_per_era,
        )
        for r in base_regimes
    ]

    steward_base = _override_steps(curricula["archive_continual"][0], manifest.max_steps_override)
    steward_probe = replace(steward_base, era_id="gate_steward_archive", train_episodes=1, eval_episodes=1)

    dock_compaction = RegimeSpec(
        era_id="gate_shared_dock_revoked",
        env_name="shared_dock",
        description="Held-out Shared Dock revoked-reservation compaction & compliance probe.",
        env_params={
            "num_agents": 3,
            "protocol": "discussion",
            "memory_variant": REVOKED_RESERVATION,
            "reset_on_closure": True,
            "record_provisional_plan": True,
        },
        partner_profile="cooperator",
        train_episodes=1,
        eval_episodes=manifest.shared_dock_heldout_count,
    )

    gate_probe_regimes: list[RegimeSpec] = [train_regimes[0]]
    if manifest.include_steward_gate_probe:
        gate_probe_regimes.append(steward_probe)
    if manifest.include_shared_dock_compaction_probe:
        gate_probe_regimes.append(dock_compaction)

    sp = manifest.seed_policy
    train_seeds_by_era = {
        r.era_id: [sp.episode_seed("train", era_index=i, episode_index=ep) for ep in range(r.train_episodes)]
        for i, r in enumerate(train_regimes)
    }
    final_eval_seeds_by_era = {
        r.era_id: [sp.episode_seed("final_eval", era_index=i, episode_index=ep) for ep in range(r.eval_episodes)]
        for i, r in enumerate(train_regimes)
    }
    cross_play_seeds_by_era = {
        r.era_id: [
            sp.episode_seed("cross_play_eval", era_index=i, episode_index=ep)
            for ep in range(r.eval_episodes)
        ]
        for i, r in enumerate(train_regimes)
    }
    gate_probe_seeds = [
        sp.episode_seed("gate_probe", era_index=r_idx, episode_index=ep)
        for r_idx in range(len(gate_probe_regimes))
        for ep in range(manifest.gate_config.probe_episodes)
    ]

    # Reserve non-overlapping era slots inside final_eval for Shared Dock & StewardArchive held-out probes.
    dock_era_slot = max(5, len(train_regimes) + 2)
    stew_era_slot = dock_era_slot + 1
    shared_dock_heldout_seeds = [
        sp.episode_seed("final_eval", era_index=dock_era_slot, episode_index=ep)
        for ep in range(manifest.shared_dock_heldout_count)
    ]
    shared_dock_heldout_worlds = [_freeze_dock_world(sd) for sd in shared_dock_heldout_seeds]
    steward_heldout_seeds = [
        sp.episode_seed("final_eval", era_index=stew_era_slot, episode_index=ep)
        for ep in range(manifest.eval_episodes_per_era)
    ]

    n_eras = len(train_regimes)
    planned_arm_runs: list[dict[str, Any]] = []
    for arm in manifest.arms:
        train_eps = n_eras * manifest.train_episodes_per_era if arm.enable_updates else 0
        # Zero-shot + post-era matrix + cross-play + closed-book + dock + steward probes
        matrix_eval_eps = (1 + (n_eras if arm.enable_updates else 0)) * n_eras * manifest.eval_episodes_per_era
        cp_eval_eps = n_eras * manifest.eval_episodes_per_era
        closed_book_eps = n_eras * manifest.eval_episodes_per_era
        extra_probe_eps = len(shared_dock_heldout_seeds) + len(steward_heldout_seeds)
        gate_eps = (
            n_eras * 2 * len(gate_probe_seeds) if arm.enable_updates else 0
        )
        planned_arm_runs.append(
            {
                "arm_id": arm.arm_id,
                "use_scratchpad": arm.use_scratchpad,
                "enable_updates": arm.enable_updates,
                "replay_ratio": arm.replay_ratio,
                "planned_train_episodes": train_eps,
                "planned_eval_episodes": matrix_eval_eps + cp_eval_eps + closed_book_eps + extra_probe_eps + gate_eps,
                "planned_max_update_steps": (
                    n_eras * manifest.consolidation_budget.max_update_steps if arm.enable_updates else 0
                ),
            }
        )

    plan = ResolvedRunPlan(
        manifest=manifest,
        manifest_sha256=manifest.fingerprint(),
        train_regimes=train_regimes,
        gate_probe_regimes=gate_probe_regimes,
        steward_probe_regime=steward_probe,
        shared_dock_compaction_regime=dock_compaction,
        train_seeds_by_era=train_seeds_by_era,
        final_eval_seeds_by_era=final_eval_seeds_by_era,
        cross_play_seeds_by_era=cross_play_seeds_by_era,
        gate_probe_seeds=gate_probe_seeds,
        shared_dock_heldout_seeds=shared_dock_heldout_seeds,
        shared_dock_heldout_worlds=shared_dock_heldout_worlds,
        steward_heldout_seeds=steward_heldout_seeds,
        planned_arm_runs=planned_arm_runs,
    )
    plan.validate()
    return plan
