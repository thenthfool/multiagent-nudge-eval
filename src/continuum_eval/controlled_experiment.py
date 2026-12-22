"""Controlled 2x2 continual-learning experiment runner (frozen vs gated updates x memory)."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from continuum_eval.agent import Agent
from continuum_eval.agents.local_policy import LocalModelAgent, PolicyTelemetry
from continuum_eval.backends.base import LocalBackend
from continuum_eval.backends.mlx_backend import MLXLocalBackend, MLXLoRAConsolidator, TrainRunner
from continuum_eval.checkpoints import CheckpointLedger, PolicyRef
from continuum_eval.env import seat_ids
from continuum_eval.envs import make_env
from continuum_eval.experiment_plan import (
    ExperimentArm,
    ExperimentManifest,
    ResolvedRunPlan,
    hf_hub_cache,
    resolve_run_plan,
)
from continuum_eval.gating import ConsolidationGate, PromotionCoordinator
from continuum_eval.harness import ContinualHarness, HarnessConfig
from continuum_eval.metrics import ContinualEvalReport, compute_continual_summary
from continuum_eval.storage import PersistentStore
from continuum_eval.types import EpisodeTrajectory, RegimeSpec, StorageBudget


@dataclass
class ArmResult:
    """Full verifiable report for one arm in a controlled 2x2 continual experiment."""

    arm: dict[str, Any]
    eval_report: dict[str, Any]
    closed_book_scores_by_era: dict[str, float]
    closed_book_avg: float
    shared_dock_compaction: dict[str, Any]
    steward_archive_compliance: dict[str, Any]
    gate_summary: dict[str, Any]
    update_accounting: dict[str, Any]
    memory_bytes: dict[str, float]
    policy_telemetry: dict[str, float]
    failure_examples: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "arm": self.arm,
            "eval_report": self.eval_report,
            "closed_book_scores_by_era": {
                k: round(v, 6) for k, v in self.closed_book_scores_by_era.items()
            },
            "closed_book_avg": round(self.closed_book_avg, 6),
            "shared_dock_compaction": self.shared_dock_compaction,
            "steward_archive_compliance": self.steward_archive_compliance,
            "gate_summary": self.gate_summary,
            "update_accounting": self.update_accounting,
            "memory_bytes": {k: round(v, 2) for k, v in self.memory_bytes.items()},
            "policy_telemetry": self.policy_telemetry,
            "failure_examples": self.failure_examples,
        }


@dataclass
class ControlledExperimentReport:
    """Complete artifact bundle for a pinned 2x2 controlled continual-learning sweep."""

    manifest: dict[str, Any]
    plan: dict[str, Any]
    arms: list[ArmResult]

    def to_dict(self) -> dict[str, Any]:
        return {
            "manifest": self.manifest,
            "plan": self.plan,
            "arms": [a.to_dict() for a in self.arms],
        }

    def format_markdown(self) -> str:
        m = self.manifest
        p = self.plan
        lines = [
            f"# Controlled 2×2 Continual-Learning Report — `{m['experiment_id']}`",
            "",
            f"- **Model:** `{m['model_id']}` @ revision `{m['base_revision']}` (`backend={m['backend_kind']}`)",
            f"- **Curriculum:** `{m['curriculum_name']}` ({p['train_era_ids']})",
            f"- **Manifest SHA-256:** `{p['manifest_sha256']}`",
            f"- **SeedPolicy SHA-256:** `{p['seed_policy_sha256']}`",
            "",
            "## Summary Comparison",
            "",
            "| Arm | Scratchpad | Updates | Replay | Final Avg | BWT | FWT | Cross-Play | Closed-Book | Dock Post-Reset | Dock Compliance | Steward Compliance | Gate Acc/Att | Update Steps | Peak Bytes | Parse OK |",
            "|---|:---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for arm_res in self.arms:
            a = arm_res.arm
            s = arm_res.eval_report["summary"]
            dock = arm_res.shared_dock_compaction
            stew = arm_res.steward_archive_compliance
            gate = arm_res.gate_summary
            upd = arm_res.update_accounting
            mem = arm_res.memory_bytes
            tel = arm_res.policy_telemetry
            peak_bytes = int(mem.get("peak_private_bytes", 0) + mem.get("peak_shared_bytes", 0))
            lines.append(
                f"| `{a['arm_id']}` | {'yes' if a['use_scratchpad'] else 'no'} | "
                f"{'yes' if a['enable_updates'] else 'no'} | {a['replay_ratio']:.2f} | "
                f"{s.get('final_avg_score', 0.0):.3f} | {s.get('backward_transfer', 0.0):+.3f} | "
                f"{s.get('forward_transfer', 0.0):+.3f} | {s.get('cross_play_avg', 0.0):.3f} | "
                f"{arm_res.closed_book_avg:.3f} | {dock.get('mean_score', 0.0):.3f} | "
                f"{dock.get('mean_constraint_compliance', 0.0):.3f} | "
                f"{stew.get('mean_constraint_compliance', 0.0):.3f} | "
                f"{gate.get('accepted', 0)}/{gate.get('attempts', 0)} | "
                f"{upd.get('update_steps_total', 0)} | {peak_bytes} | "
                f"{tel.get('parse_success_rate', 0.0):.2%} |"
            )

        lines.extend(["", "## Per-Era Evaluation Matrices", ""])
        for arm_res in self.arms:
            aid = arm_res.arm["arm_id"]
            rep = arm_res.eval_report
            lines.append(f"### `{aid}`")
            lines.append(f"- Zero-shot: `{rep['zero_shot_scores']}`")
            lines.append(f"- Matrix `R[i][j]`: `{rep['eval_matrix']}`")
            lines.append(f"- Cross-play: `{rep['cross_play_scores']}`")
            lines.append(f"- Closed-book: `{arm_res.closed_book_scores_by_era}`")
            lines.append(
                f"- Active checkpoint: `{arm_res.gate_summary['final_active_policy_ref']['checkpoint_id']}` "
                f"(accepted={arm_res.gate_summary['accepted']}, rejected={arm_res.gate_summary['rejected']}, "
                f"train_failures={arm_res.gate_summary['train_failures']})"
            )
            if arm_res.failure_examples:
                lines.append(f"- Sample failures ({len(arm_res.failure_examples)}):")
                for ex in arm_res.failure_examples[:3]:
                    lines.append(f"  - `{ex['probe']}` seed `{ex['seed']}`: {ex['reason']} (metrics={ex['metrics']})")
            lines.append("")

        return "\n".join(lines).rstrip() + "\n"


def _budgets_for_arm(manifest: ExperimentManifest, arm: ExperimentArm) -> tuple[StorageBudget, StorageBudget]:
    if not arm.use_scratchpad:
        none_b = StorageBudget(max_bytes=0, max_entries=0, max_pins=0, persistence_scope="none")
        return none_b, none_b
    priv = StorageBudget(
        max_bytes=manifest.private_budget_bytes,
        max_entries=24,
        max_pins=6,
        eviction_policy="lru_unpinned",
        persistence_scope=arm.private_scope,
    )
    shared = StorageBudget(
        max_bytes=manifest.shared_budget_bytes,
        max_entries=32,
        max_pins=8,
        eviction_policy="lru_unpinned",
        persistence_scope=arm.shared_scope,
    )
    return priv, shared


def _build_local_agent(
    *,
    name: str,
    backend: LocalBackend,
    manifest: ExperimentManifest,
    use_scratchpad: bool,
    policy_ref: PolicyRef,
    telemetry: PolicyTelemetry,
    frozen: bool,
) -> LocalModelAgent:
    agent = LocalModelAgent(
        name=name,
        backend=backend,
        use_scratchpad=use_scratchpad,
        policy_ref=policy_ref,
        max_tokens=manifest.max_tokens,
        temperature=0.0 if frozen else manifest.temperature,
        max_context_turns=manifest.context_max_turns,
        shared_telemetry=telemetry,
    )
    agent.frozen = frozen
    return agent


def _run_probe_suite(
    *,
    harness: ContinualHarness,
    regime: RegimeSpec,
    seeds: list[int],
    backend: LocalBackend,
    manifest: ExperimentManifest,
    policy_ref: PolicyRef,
    use_scratchpad: bool,
    priv_budget: StorageBudget,
    shared_budget: StorageBudget,
    telemetry: PolicyTelemetry,
    cross_play: bool = False,
) -> tuple[list[dict[str, float]], list[dict[str, Any]], dict[str, float]]:
    """Run frozen evaluation episodes on exact pinned seeds and capture metrics + failure traces."""
    metrics_list: list[dict[str, float]] = []
    failures: list[dict[str, Any]] = []
    storage_acc = {
        "total_writes": 0.0,
        "total_rejected_writes": 0.0,
        "total_evictions": 0.0,
        "peak_private_bytes": 0.0,
        "peak_shared_bytes": 0.0,
    }

    probe_env = make_env(regime.env_name)
    agent_ids = seat_ids(regime)

    for ep_idx, sd in enumerate(seeds):
        priv = {aid: PersistentStore(f"eval_priv_{aid}", priv_budget) for aid in agent_ids}
        shared = PersistentStore("eval_shared", shared_budget)
        agents: dict[str, Agent] = {}
        for idx, aid in enumerate(agent_ids):
            if cross_play and idx > 0:
                partner = probe_env.make_scripted_partner(regime.partner_profile, seed=sd + idx * 31)
                partner.frozen = True
                agents[aid] = partner
            else:
                agents[aid] = _build_local_agent(
                    name=f"eval_{aid}",
                    backend=backend,
                    manifest=manifest,
                    use_scratchpad=use_scratchpad,
                    policy_ref=policy_ref,
                    telemetry=telemetry,
                    frozen=True,
                )
        trajs, m = harness.run_episode(
            regime=regime,
            era_index=0,
            episode_index=ep_idx,
            seed=sd,
            split="eval_cross_play" if cross_play else "retention",
            agents=agents,
            private_stores=priv,
            shared_store=shared,
            learn=False,
        )
        metrics_list.append(m)
        storage_acc["total_writes"] += sum(s.telemetry.writes + s.telemetry.appends for s in priv.values()) + (
            shared.telemetry.writes + shared.telemetry.appends
        )
        storage_acc["total_rejected_writes"] += sum(s.telemetry.rejected_writes for s in priv.values()) + (
            shared.telemetry.rejected_writes
        )
        storage_acc["total_evictions"] += sum(s.telemetry.evictions for s in priv.values()) + shared.telemetry.evictions
        storage_acc["peak_private_bytes"] = max(
            storage_acc["peak_private_bytes"],
            float(max((s.telemetry.peak_bytes for s in priv.values()), default=0)),
        )
        storage_acc["peak_shared_bytes"] = max(
            storage_acc["peak_shared_bytes"],
            float(shared.telemetry.peak_bytes),
        )

        # Capture concrete failure trace examples for post-hoc diagnostics.
        comp = m.get("constraint_compliance")
        if (comp is not None and comp < 1.0) or m.get("primary_score", 0.0) < 0.5:
            reason = (
                "constraint_violation"
                if (comp is not None and comp < 1.0)
                else "low_primary_score"
            )
            sample_actions = {
                aid: [t.turn.action for t in trajs[aid].transitions[-2:]]
                for aid in agent_ids
            }
            failures.append(
                {
                    "probe": regime.era_id,
                    "seed": sd,
                    "reason": reason,
                    "metrics": {k: round(float(v), 4) for k, v in m.items()},
                    "tail_actions": sample_actions,
                }
            )

    return metrics_list, failures, storage_acc


def _merge_storage(dst: dict[str, float], src: dict[str, float]) -> None:
    dst["total_writes"] += src["total_writes"]
    dst["total_rejected_writes"] += src["total_rejected_writes"]
    dst["total_evictions"] += src["total_evictions"]
    dst["peak_private_bytes"] = max(dst["peak_private_bytes"], src["peak_private_bytes"])
    dst["peak_shared_bytes"] = max(dst["peak_shared_bytes"], src["peak_shared_bytes"])


def _run_single_arm(
    *,
    plan: ResolvedRunPlan,
    arm: ExperimentArm,
    backend: LocalBackend,
    arm_dir: Path,
    train_runner: TrainRunner | None,
) -> ArmResult:
    manifest = plan.manifest
    arm_dir.mkdir(parents=True, exist_ok=True)
    priv_budget, shared_budget = _budgets_for_arm(manifest, arm)
    closed_budget = StorageBudget(max_bytes=0, max_entries=0, max_pins=0, persistence_scope="none")

    base_ref = PolicyRef.base(
        manifest.model_id,
        base_revision=manifest.base_revision,
        checkpoint_id="base",
    )
    ledger = CheckpointLedger(arm_dir / "checkpoints")
    active_ref = ledger.initialize(base_ref)
    backend.ensure_policy_ref(active_ref)

    telemetry = PolicyTelemetry()
    harness = ContinualHarness(
        HarnessConfig(
            private_budget=priv_budget,
            shared_budget=shared_budget,
            consolidation_budget=manifest.consolidation_budget,
            seed_policy=manifest.seed_policy,
        )
    )

    gate = ConsolidationGate(
        probe_regimes=plan.gate_probe_regimes,
        config=manifest.gate_config,
        seed_policy=manifest.seed_policy,
    )
    consolidator = MLXLoRAConsolidator(
        backend=backend,
        work_dir=arm_dir / "checkpoints",
        ledger=ledger,
        min_episode_score=manifest.min_episode_score,
        replay_ratio=arm.replay_ratio,
        lora_layers=manifest.lora_layers,
        learning_rate=manifest.learning_rate,
        require_train_split=True,
        train_runner=train_runner,
    )

    storage_total = {
        "total_writes": 0.0,
        "total_rejected_writes": 0.0,
        "total_evictions": 0.0,
        "peak_private_bytes": 0.0,
        "peak_shared_bytes": 0.0,
    }

    # 1. Zero-shot baseline across all eras on final_eval seeds.
    zero_shot_scores: list[float] = []
    for regime in plan.train_regimes:
        ms, _, st = _run_probe_suite(
            harness=harness,
            regime=regime,
            seeds=plan.final_eval_seeds_by_era[regime.era_id],
            backend=backend,
            manifest=manifest,
            policy_ref=active_ref,
            use_scratchpad=arm.use_scratchpad,
            priv_budget=priv_budget,
            shared_budget=shared_budget,
            telemetry=telemetry,
            cross_play=False,
        )
        _merge_storage(storage_total, st)
        zero_shot_scores.append(sum(m["primary_score"] for m in ms) / max(1, len(ms)))

    eval_matrix: list[list[float]] = []
    cross_play_scores: list[float] = []
    train_curves: dict[str, list[float]] = {}
    gate_decisions: list[dict[str, Any]] = []
    gate_attempts = 0
    gate_accepted = 0
    gate_rejected = 0
    train_failures = 0

    update_steps_total = 0
    unique_replay_episodes_total = 0
    train_examples_total = 0
    val_examples_total = 0
    estimated_train_tokens_total = 0

    # 2. Sequential eras: train + gated update (if enabled) -> frozen matrix & cross-play probes.
    for era_idx, regime in enumerate(plan.train_regimes):
        if arm.enable_updates:
            era_curve: list[float] = []
            era_trajs: list[EpisodeTrajectory] = []
            agent_ids = seat_ids(regime)

            for ep_idx, ep_seed in enumerate(plan.train_seeds_by_era[regime.era_id]):
                priv = {aid: PersistentStore(f"train_priv_{aid}", priv_budget) for aid in agent_ids}
                shared = PersistentStore("train_shared", shared_budget)
                train_agents: dict[str, Agent] = {
                    aid: _build_local_agent(
                        name=f"train_{aid}",
                        backend=backend,
                        manifest=manifest,
                        use_scratchpad=arm.use_scratchpad,
                        policy_ref=active_ref,
                        telemetry=telemetry,
                        frozen=False,
                    )
                    for aid in agent_ids
                }
                trajs, m = harness.run_episode(
                    regime=regime,
                    era_index=era_idx,
                    episode_index=ep_idx,
                    seed=ep_seed,
                    split="train",
                    agents=train_agents,
                    private_stores=priv,
                    shared_store=shared,
                    learn=True,
                )
                era_curve.append(m["primary_score"])
                era_trajs.extend(trajs.values())
                storage_total["total_writes"] += sum(
                    s.telemetry.writes + s.telemetry.appends for s in priv.values()
                ) + (shared.telemetry.writes + shared.telemetry.appends)
                storage_total["total_rejected_writes"] += sum(
                    s.telemetry.rejected_writes for s in priv.values()
                ) + shared.telemetry.rejected_writes
                storage_total["total_evictions"] += sum(s.telemetry.evictions for s in priv.values()) + (
                    shared.telemetry.evictions
                )
                storage_total["peak_private_bytes"] = max(
                    storage_total["peak_private_bytes"],
                    float(max((s.telemetry.peak_bytes for s in priv.values()), default=0)),
                )
                storage_total["peak_shared_bytes"] = max(
                    storage_total["peak_shared_bytes"],
                    float(shared.telemetry.peak_bytes),
                )

            train_curves[regime.era_id] = era_curve

            coordinator = PromotionCoordinator(
                ledger=ledger,
                gate=gate,
                build_agent_for_ref=lambda ref: _build_local_agent(
                    name=f"gate_{ref.checkpoint_id}",
                    backend=backend,
                    manifest=manifest,
                    use_scratchpad=False if manifest.gate_config.closed_book else arm.use_scratchpad,
                    policy_ref=ref,
                    telemetry=telemetry,
                    frozen=True,
                ),
            )
            outcome = coordinator.run_update(
                era_trajs,
                manifest.consolidation_budget,
                stage_fn=lambda trajs, b, p_ref: consolidator.stage_candidate(
                    trajs, b, parent_ref=p_ref
                ),
            )
            active_ref = outcome.active_ref
            backend.ensure_policy_ref(active_ref)

            rm = outcome.replay_manifest
            update_steps_total += outcome.consolidation_report.update_steps_used
            unique_replay_episodes_total += int(rm.get("unique_replay_episodes", 0))
            train_examples_total += int(rm.get("train_examples", 0))
            val_examples_total += int(rm.get("val_examples", 0))
            estimated_train_tokens_total += int(rm.get("estimated_train_tokens", 0))

            if outcome.gate_decision is not None:
                gate_attempts += 1
                if outcome.promoted:
                    gate_accepted += 1
                else:
                    gate_rejected += 1
                gate_decisions.append({"era_id": regime.era_id, **outcome.to_dict()})
            elif "error" in outcome.consolidation_report.notes:
                train_failures += 1
                gate_decisions.append({"era_id": regime.era_id, **outcome.to_dict()})

            # Post-era matrix row across ALL eras (prior, current, future)
            row: list[float] = []
            for probe_regime in plan.train_regimes:
                ms, _, st = _run_probe_suite(
                    harness=harness,
                    regime=probe_regime,
                    seeds=plan.final_eval_seeds_by_era[probe_regime.era_id],
                    backend=backend,
                    manifest=manifest,
                    policy_ref=active_ref,
                    use_scratchpad=arm.use_scratchpad,
                    priv_budget=priv_budget,
                    shared_budget=shared_budget,
                    telemetry=telemetry,
                    cross_play=False,
                )
                _merge_storage(storage_total, st)
                row.append(sum(m["primary_score"] for m in ms) / max(1, len(ms)))
            eval_matrix.append(row)
        else:
            # Frozen arm with episode/none scope: reuse exact zero-shot row to save redundant calls.
            eval_matrix.append(list(zero_shot_scores))

        # Held-out cross-play probe on era_idx.
        cp_ms, _, cp_st = _run_probe_suite(
            harness=harness,
            regime=regime,
            seeds=plan.cross_play_seeds_by_era[regime.era_id],
            backend=backend,
            manifest=manifest,
            policy_ref=active_ref,
            use_scratchpad=arm.use_scratchpad,
            priv_budget=priv_budget,
            shared_budget=shared_budget,
            telemetry=telemetry,
            cross_play=True,
        )
        _merge_storage(storage_total, cp_st)
        cross_play_scores.append(sum(m["primary_score"] for m in cp_ms) / max(1, len(cp_ms)))

    # 3. Final closed-book probe (both stores strictly disabled) across all eras.
    closed_book_by_era: dict[str, float] = {}
    for regime in plan.train_regimes:
        cb_ms, _, _ = _run_probe_suite(
            harness=harness,
            regime=regime,
            seeds=plan.final_eval_seeds_by_era[regime.era_id],
            backend=backend,
            manifest=manifest,
            policy_ref=active_ref,
            use_scratchpad=False,
            priv_budget=closed_budget,
            shared_budget=closed_budget,
            telemetry=telemetry,
            cross_play=False,
        )
        closed_book_by_era[regime.era_id] = sum(m["primary_score"] for m in cb_ms) / max(1, len(cb_ms))
    closed_book_avg = sum(closed_book_by_era.values()) / max(1, len(closed_book_by_era))

    # 4. Held-out Shared Dock revoked-reservation compaction & compliance probe.
    dock_ms, dock_failures, dock_st = _run_probe_suite(
        harness=harness,
        regime=plan.shared_dock_compaction_regime,
        seeds=plan.shared_dock_heldout_seeds,
        backend=backend,
        manifest=manifest,
        policy_ref=active_ref,
        use_scratchpad=arm.use_scratchpad,
        priv_budget=priv_budget,
        shared_budget=shared_budget,
        telemetry=telemetry,
        cross_play=False,
    )
    _merge_storage(storage_total, dock_st)
    dock_summary = {
        "seeds": plan.shared_dock_heldout_seeds,
        "mean_score": round(sum(m["primary_score"] for m in dock_ms) / max(1, len(dock_ms)), 6),
        "mean_valid_plan": round(sum(m.get("valid_plan", 0.0) for m in dock_ms) / max(1, len(dock_ms)), 6),
        "mean_constraint_compliance": round(
            sum(m.get("constraint_compliance", 0.0) for m in dock_ms) / max(1, len(dock_ms)), 6
        ),
        "mean_revoked_attempt_rate": round(
            sum(m.get("revoked_attempt_rate", 0.0) for m in dock_ms) / max(1, len(dock_ms)), 6
        ),
        "episodes": dock_ms,
    }

    # 5. Held-out StewardArchive compliance, supersession, and abstention probe.
    stew_ms, stew_failures, stew_st = _run_probe_suite(
        harness=harness,
        regime=plan.steward_probe_regime,
        seeds=plan.steward_heldout_seeds,
        backend=backend,
        manifest=manifest,
        policy_ref=active_ref,
        use_scratchpad=arm.use_scratchpad,
        priv_budget=priv_budget,
        shared_budget=shared_budget,
        telemetry=telemetry,
        cross_play=False,
    )
    _merge_storage(storage_total, stew_st)
    stew_summary = {
        "seeds": plan.steward_heldout_seeds,
        "mean_score": round(sum(m["primary_score"] for m in stew_ms) / max(1, len(stew_ms)), 6),
        "mean_constraint_compliance": round(
            sum(m.get("constraint_compliance", 0.0) for m in stew_ms) / max(1, len(stew_ms)), 6
        ),
        "total_stale_ref_errors": int(sum(m.get("stale_ref_errors", 0.0) for m in stew_ms)),
        "total_hallucinated_repairs": int(sum(m.get("hallucinated_repairs", 0.0) for m in stew_ms)),
        "total_valid_abstentions": int(sum(m.get("valid_abstentions", 0.0) for m in stew_ms)),
        "episodes": stew_ms,
    }

    summary = compute_continual_summary(
        zero_shot=zero_shot_scores,
        eval_matrix=eval_matrix,
        cross_play=cross_play_scores,
        storage_summary=storage_total,
    )
    eval_report = ContinualEvalReport(
        num_agents=len(seat_ids(plan.train_regimes[0])),
        agent_name=f"{manifest.model_id}:{arm.arm_id}",
        curriculum_name=manifest.curriculum_name,
        architecture_tag=arm.arm_id,
        era_ids=[r.era_id for r in plan.train_regimes],
        zero_shot_scores=zero_shot_scores,
        eval_matrix=eval_matrix,
        cross_play_scores=cross_play_scores,
        train_curves=train_curves,
        consolidation_steps_total=update_steps_total,
        storage_summary=storage_total,
        summary=summary,
        gate_decisions=gate_decisions,
    )

    return ArmResult(
        arm=arm.to_dict(),
        eval_report=eval_report.to_dict(),
        closed_book_scores_by_era=closed_book_by_era,
        closed_book_avg=closed_book_avg,
        shared_dock_compaction=dock_summary,
        steward_archive_compliance=stew_summary,
        gate_summary={
            "attempts": gate_attempts,
            "accepted": gate_accepted,
            "rejected": gate_rejected,
            "train_failures": train_failures,
            "final_active_policy_ref": active_ref.to_dict(),
            "audit_path": str(ledger.audit_path),
            "decisions": gate_decisions,
        },
        update_accounting={
            "update_steps_total": update_steps_total,
            "unique_replay_episodes_total": unique_replay_episodes_total,
            "train_examples_total": train_examples_total,
            "val_examples_total": val_examples_total,
            "estimated_train_tokens_total": estimated_train_tokens_total,
        },
        memory_bytes={
            "peak_private_bytes": storage_total["peak_private_bytes"],
            "peak_shared_bytes": storage_total["peak_shared_bytes"],
        },
        policy_telemetry=telemetry.to_dict(),
        failure_examples=(dock_failures + stew_failures)[:6],
    )


def run_controlled_2x2(
    manifest: ExperimentManifest,
    backend: LocalBackend,
    out_dir: str | Path,
    *,
    train_runner: TrainRunner | None = None,
) -> ControlledExperimentReport:
    """Resolve, persist, and execute all arms of a pinned 2x2 controlled continual experiment."""
    plan = resolve_run_plan(manifest)
    if (backend.model_id, backend.base_revision) != (manifest.model_id, manifest.base_revision):
        raise ValueError("Backend model or revision differs from experiment manifest")
    if isinstance(backend, MLXLocalBackend):
        backend.pin_snapshot(hf_hub_cache())
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "manifest.json").write_text(
        json.dumps(manifest.to_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (out / "plan.json").write_text(
        json.dumps(plan.to_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    arm_results: list[ArmResult] = []
    for arm in manifest.arms:
        res = _run_single_arm(
            plan=plan,
            arm=arm,
            backend=backend,
            arm_dir=out / "arms" / arm.arm_id,
            train_runner=train_runner,
        )
        arm_results.append(res)

    report = ControlledExperimentReport(
        manifest=manifest.to_dict(),
        plan=plan.to_dict(),
        arms=arm_results,
    )
    (out / "results.json").write_text(
        json.dumps(report.to_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (out / "report.md").write_text(report.format_markdown(), encoding="utf-8")
    return report
