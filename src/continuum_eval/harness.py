"""Continual multi-agent evaluation harness with leak-free retention & cross-play probes."""

from __future__ import annotations

import copy
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from continuum_eval.agent import Agent
from continuum_eval.agents.local_policy import LocalModelAgent
from continuum_eval.backends.mlx_backend import MLXLoRAConsolidator
from continuum_eval.env import MultiAgentEnv, seat_ids
from continuum_eval.envs import make_env
from continuum_eval.gating import ConsolidationGate, PromotionCoordinator
from continuum_eval.metrics import ContinualEvalReport, compute_continual_summary
from continuum_eval.seeds import SeedPolicy
from continuum_eval.storage import PersistentStore
from continuum_eval.types import (
    ConsolidationBudget,
    EpisodeTrajectory,
    RegimeSpec,
    SplitName,
    StepTransition,
    StorageBudget,
)

AgentFactory = Callable[[str], Agent]


@dataclass
class HarnessConfig:
    """Configuration for a continual multi-agent evaluation run."""

    private_budget: StorageBudget = field(
        default_factory=lambda: StorageBudget(
            max_bytes=2048,
            max_entries=24,
            max_pins=6,
            eviction_policy="lru_unpinned",
            persistence_scope="lifetime",
        )
    )
    shared_budget: StorageBudget = field(
        default_factory=lambda: StorageBudget(
            max_bytes=3072,
            max_entries=32,
            max_pins=8,
            eviction_policy="lru_unpinned",
            persistence_scope="episode",
        )
    )
    consolidation_budget: ConsolidationBudget = field(
        default_factory=lambda: ConsolidationBudget(
            max_update_steps=16,
            max_replay_episodes=24,
        )
    )
    consolidate_every_n_episodes: int = 2
    base_seed: int = 0
    export_rlvr_path: str | None = None
    skip_redundant_static_probes: bool = True
    seed_policy: SeedPolicy | None = None
    consolidation_gate: ConsolidationGate | None = None


class ContinualHarness:
    """Orchestrates multi-era training rollouts, context resets, consolidation, and probes."""

    def __init__(self, config: HarnessConfig | None = None) -> None:
        self.config = config or HarnessConfig()

    def run_episode(
        self,
        regime: RegimeSpec,
        era_index: int,
        episode_index: int,
        seed: int,
        split: SplitName,
        agents: dict[str, Agent],
        private_stores: dict[str, PersistentStore],
        shared_store: PersistentStore,
        *,
        learn: bool,
        environment: MultiAgentEnv | None = None,
    ) -> tuple[dict[str, EpisodeTrajectory], dict[str, float]]:
        env = make_env(regime.env_name) if environment is None else environment
        if env.name != regime.env_name:
            raise ValueError("episode environment must match its regime")
        obs = env.reset(
            seed=seed,
            regime=regime,
            era_index=era_index,
            episode_index=episode_index,
            private_stores=private_stores,
            shared_store=shared_store,
        )
        agent_ids = env.agent_ids()

        for aid in agent_ids:
            agents[aid].reset_episode(
                aid,
                {
                    "env_name": regime.env_name,
                    "era_id": regime.era_id,
                    "era_index": era_index,
                    "episode_index": episode_index,
                    "seed": seed,
                    "split": split,
                },
            )

        trajectories = {
            aid: EpisodeTrajectory(
                env_name=regime.env_name,
                era_id=regime.era_id,
                era_index=era_index,
                episode_index=episode_index,
                seed=seed,
                split=split,
                agent_id=aid,
            )
            for aid in agent_ids
        }

        done = False
        while not done:
            turns = {
                aid: agents[aid].act(obs[aid], private_stores[aid], shared_store)
                for aid in agent_ids
            }
            next_obs, rewards, done, infos, context_reset = env.step(
                turns, private_stores, shared_store
            )
            for aid in agent_ids:
                transition = StepTransition(
                    agent_id=aid,
                    step=obs[aid].step + 1,
                    observation=obs[aid],
                    turn=turns[aid],
                    reward=rewards[aid],
                    done=done,
                    info=infos[aid],
                    next_observation=next_obs[aid],
                )
                trajectories[aid].transitions.append(transition)
                trajectories[aid].total_reward += rewards[aid]
                if learn and not agents[aid].frozen:
                    agents[aid].observe_transition(transition)

            if context_reset:
                for aid in agent_ids:
                    agents[aid].on_context_reset(reason="shift_handoff", step=next_obs[aid].step)

            obs = next_obs

        ep_metrics = env.episode_metrics()
        for aid in agent_ids:
            trajectories[aid].metrics = dict(ep_metrics)
            trajectories[aid].storage_telemetry = {
                "private": private_stores[aid].telemetry.to_dict(),
                "shared": shared_store.telemetry.to_dict(),
            }
            if learn and not agents[aid].frozen:
                agents[aid].on_episode_end(trajectories[aid])

        return trajectories, ep_metrics

    def _eval_frozen_on_regime(
        self,
        regime: RegimeSpec,
        era_index: int,
        live_agents: dict[str, Agent],
        live_private_stores: dict[str, PersistentStore],
        live_shared_store: PersistentStore,
        *,
        cross_play: bool,
        split: SplitName,
        telemetry_acc: dict[str, float] | None = None,
    ) -> float:
        """Evaluate frozen clones on disjoint held-out seeds without mutating live state."""
        if self.config.seed_policy is not None:
            band = "cross_play_eval" if cross_play else "final_eval"
            seed_base = self.config.seed_policy.episode_seed(band, era_index=era_index, episode_index=0)
        else:
            seed_base = (
                self.config.base_seed
                + regime.seed_offset
                + (90_000 if cross_play else 50_000)
            )
        scores: list[float] = []
        env_template = make_env(regime.env_name)
        dummy_stores = {
            aid: PersistentStore(f"dummy_{aid}", self.config.private_budget)
            for aid in live_agents
        }
        env_template.reset(
            seed=seed_base,
            regime=regime,
            era_index=era_index,
            episode_index=0,
            private_stores=dummy_stores,
            shared_store=PersistentStore("dummy_shared", self.config.shared_budget),
        )
        agent_ids = env_template.agent_ids()

        for ep in range(regime.eval_episodes):
            if self.config.seed_policy is not None:
                band = "cross_play_eval" if cross_play else "final_eval"
                ep_seed = self.config.seed_policy.episode_seed(
                    band, era_index=era_index, episode_index=ep
                )
            else:
                ep_seed = seed_base + ep
            eval_agents: dict[str, Agent] = {}
            eval_priv: dict[str, PersistentStore] = {}

            for idx, aid in enumerate(agent_ids):
                if cross_play and idx > 0:
                    partner = env_template.make_scripted_partner(
                        regime.partner_profile, seed=ep_seed + idx * 31
                    )
                    partner.frozen = True
                    eval_agents[aid] = partner
                    eval_priv[aid] = PersistentStore(f"partner_{aid}", self.config.private_budget)
                else:
                    eval_agents[aid] = live_agents[aid].clone_frozen()
                    cloned_priv = live_private_stores[aid].clone()
                    cloned_priv.on_boundary("episode")
                    eval_priv[aid] = cloned_priv

            eval_shared = live_shared_store.clone()
            eval_shared.on_boundary("episode")

            _, metrics = self.run_episode(
                regime=regime,
                era_index=era_index,
                episode_index=ep,
                seed=ep_seed,
                split=split,
                agents=eval_agents,
                private_stores=eval_priv,
                shared_store=eval_shared,
                learn=False,
            )
            scores.append(metrics["primary_score"])
            if telemetry_acc is not None:
                telemetry_acc["total_writes"] += sum(
                    s.telemetry.writes + s.telemetry.appends for s in eval_priv.values()
                ) + (eval_shared.telemetry.writes + eval_shared.telemetry.appends)
                telemetry_acc["total_rejected_writes"] += sum(
                    s.telemetry.rejected_writes for s in eval_priv.values()
                ) + eval_shared.telemetry.rejected_writes
                telemetry_acc["total_evictions"] += sum(
                    s.telemetry.evictions for s in eval_priv.values()
                ) + eval_shared.telemetry.evictions
                telemetry_acc["peak_private_bytes"] = max(
                    telemetry_acc["peak_private_bytes"],
                    float(max(s.telemetry.peak_bytes for s in eval_priv.values())),
                )
                telemetry_acc["peak_shared_bytes"] = max(
                    telemetry_acc["peak_shared_bytes"],
                    float(eval_shared.telemetry.peak_bytes),
                )

        return sum(scores) / max(1, len(scores))

    def evaluate_curriculum(
        self,
        curriculum_name: str,
        regimes: list[RegimeSpec],
        agent_factory: AgentFactory,
        agent_label: str | None = None,
    ) -> ContinualEvalReport:
        """Run a full multi-era continual multi-agent evaluation with retention & cross-play."""
        if not regimes:
            raise ValueError("Curriculum must contain at least one RegimeSpec.")

        # Persistent policies and private stores follow the same seats across eras.
        agent_ids = seat_ids(regimes[0])
        if any(seat_ids(regime) != agent_ids for regime in regimes[1:]):
            raise ValueError("A continual curriculum requires the same player count in every era.")
        live_agents = {aid: agent_factory(aid) for aid in agent_ids}
        live_private = {
            aid: PersistentStore(f"private_{aid}", self.config.private_budget)
            for aid in agent_ids
        }
        live_shared = PersistentStore("shared_board", self.config.shared_budget)

        # 1. Zero-shot baseline across all eras before any training occurs.
        static_telemetry: dict[str, float] = {
            "total_writes": 0.0,
            "total_rejected_writes": 0.0,
            "total_evictions": 0.0,
            "peak_private_bytes": 0.0,
            "peak_shared_bytes": 0.0,
        }
        zero_shot_scores = [
            self._eval_frozen_on_regime(
                regime=r,
                era_index=j,
                live_agents=live_agents,
                live_private_stores=live_private,
                live_shared_store=live_shared,
                cross_play=False,
                split="val_iid",
                telemetry_acc=static_telemetry,
            )
            for j, r in enumerate(regimes)
        ]

        eval_matrix: list[list[float]] = []
        cross_play_scores: list[float] = []
        train_curves: dict[str, list[float]] = {}
        consolidation_steps_total = 0
        exported_records: list[dict] = []
        gate_decisions: list[dict[str, Any]] = []

        # Fast exact path for static, episode-scoped agents whose weights and
        # episode-start stores are invariant across eras (avoids 3-5x redundant LLM calls).
        sample_agent = live_agents[agent_ids[0]]
        is_truly_static = (
            self.config.skip_redundant_static_probes
            and self.config.export_rlvr_path is None
            and not sample_agent.capabilities.uses_continual_learning
            and self.config.private_budget.persistence_scope in ("none", "episode")
            and self.config.shared_budget.persistence_scope in ("none", "episode")
        )
        if is_truly_static:
            eval_matrix = [list(zero_shot_scores) for _ in regimes]
            cross_play_scores = [
                self._eval_frozen_on_regime(
                    regime=regime,
                    era_index=i,
                    live_agents=live_agents,
                    live_private_stores=live_private,
                    live_shared_store=live_shared,
                    cross_play=True,
                    split="eval_cross_play",
                    telemetry_acc=static_telemetry,
                )
                for i, regime in enumerate(regimes)
            ]
            summary = compute_continual_summary(
                zero_shot=zero_shot_scores,
                eval_matrix=eval_matrix,
                cross_play=cross_play_scores,
                storage_summary=static_telemetry,
            )
            return ContinualEvalReport(
                num_agents=len(agent_ids),
                agent_name=agent_label or sample_agent.name,
                curriculum_name=curriculum_name,
                architecture_tag=sample_agent.capabilities.architecture_tag,
                era_ids=[r.era_id for r in regimes],
                zero_shot_scores=zero_shot_scores,
                eval_matrix=eval_matrix,
                cross_play_scores=cross_play_scores,
                train_curves={},
                consolidation_steps_total=0,
                storage_summary=static_telemetry,
                summary=summary,
            )

        # 2. Sequential continual training across eras.
        for i, regime in enumerate(regimes):
            if i > 0:
                for store in live_private.values():
                    store.on_boundary("era")
                live_shared.on_boundary("era")

            era_curve: list[float] = []
            recent_by_agent: dict[str, list[EpisodeTrajectory]] = {aid: [] for aid in agent_ids}

            for ep in range(regime.train_episodes):
                for store in live_private.values():
                    store.on_boundary("episode")
                live_shared.on_boundary("episode")

                if self.config.seed_policy is not None:
                    ep_seed = self.config.seed_policy.episode_seed(
                        "train", era_index=i, episode_index=ep
                    )
                else:
                    ep_seed = self.config.base_seed + regime.seed_offset + ep
                trajs, metrics = self.run_episode(
                    regime=regime,
                    era_index=i,
                    episode_index=ep,
                    seed=ep_seed,
                    split="train",
                    agents=live_agents,
                    private_stores=live_private,
                    shared_store=live_shared,
                    learn=True,
                )
                era_curve.append(metrics["primary_score"])

                for aid in agent_ids:
                    recent_by_agent[aid].append(trajs[aid])
                    if self.config.export_rlvr_path is not None:
                        exported_records.append(trajs[aid].to_rlvr_record())

                # Periodic mid-era consolidation for continual learners.
                if (
                    self.config.consolidate_every_n_episodes > 0
                    and (ep + 1) % self.config.consolidate_every_n_episodes == 0
                ):
                    for aid in agent_ids:
                        consolidation_steps_total += self._consolidate_agent(
                            aid, live_agents, recent_by_agent[aid], gate_decisions
                        )
                        recent_by_agent[aid] = []

            # End-of-era consolidation on any remaining trajectories.
            for aid in agent_ids:
                if recent_by_agent[aid]:
                    consolidation_steps_total += self._consolidate_agent(
                        aid, live_agents, recent_by_agent[aid], gate_decisions
                    )
                    recent_by_agent[aid] = []

            train_curves[regime.era_id] = era_curve

            # 3. Leak-free frozen evaluation across ALL eras j (retention + forward transfer).
            row: list[float] = []
            for j, probe_regime in enumerate(regimes):
                split_name: SplitName = "val_iid" if j == i else ("retention" if j < i else "eval_ood")
                score_ij = self._eval_frozen_on_regime(
                    regime=probe_regime,
                    era_index=j,
                    live_agents=live_agents,
                    live_private_stores=live_private,
                    live_shared_store=live_shared,
                    cross_play=False,
                    split=split_name,
                )
                row.append(score_ij)
            eval_matrix.append(row)

            # 4. Held-out cross-play probe on current era i.
            cp_score = self._eval_frozen_on_regime(
                regime=regime,
                era_index=i,
                live_agents=live_agents,
                live_private_stores=live_private,
                live_shared_store=live_shared,
                cross_play=True,
                split="eval_cross_play",
            )
            cross_play_scores.append(cp_score)

        # Export RLVR JSONL if requested.
        if self.config.export_rlvr_path is not None:
            out_path = Path(self.config.export_rlvr_path)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            with out_path.open("w", encoding="utf-8") as f:
                for rec in exported_records:
                    f.write(json.dumps(rec) + "\n")

        total_writes = sum(s.telemetry.writes + s.telemetry.appends for s in live_private.values()) + (
            live_shared.telemetry.writes + live_shared.telemetry.appends
        )
        total_rejected = sum(s.telemetry.rejected_writes for s in live_private.values()) + (
            live_shared.telemetry.rejected_writes
        )
        storage_summary = {
            "total_writes": float(total_writes),
            "total_rejected_writes": float(total_rejected),
            "total_evictions": float(
                sum(s.telemetry.evictions for s in live_private.values())
                + live_shared.telemetry.evictions
            ),
            "peak_private_bytes": float(max(s.telemetry.peak_bytes for s in live_private.values())),
            "peak_shared_bytes": float(live_shared.telemetry.peak_bytes),
        }

        summary = compute_continual_summary(
            zero_shot=zero_shot_scores,
            eval_matrix=eval_matrix,
            cross_play=cross_play_scores,
            storage_summary=storage_summary,
        )

        sample_agent = live_agents[agent_ids[0]]
        return ContinualEvalReport(
            num_agents=len(agent_ids),
            agent_name=agent_label or sample_agent.name,
            curriculum_name=curriculum_name,
            architecture_tag=sample_agent.capabilities.architecture_tag,
            era_ids=[r.era_id for r in regimes],
            zero_shot_scores=zero_shot_scores,
            eval_matrix=eval_matrix,
            cross_play_scores=cross_play_scores,
            train_curves=train_curves,
            consolidation_steps_total=consolidation_steps_total,
            storage_summary=storage_summary,
            summary=summary,
            gate_decisions=gate_decisions,
        )

    def _consolidate_agent(
        self,
        aid: str,
        live_agents: dict[str, Agent],
        recent_trajectories: list[EpisodeTrajectory],
        gate_decisions: list[dict[str, Any]],
    ) -> int:
        """Run bounded consolidation, staging and gating updates when a ConsolidationGate is set."""
        agent = live_agents[aid]
        gate = self.config.consolidation_gate
        budget = self.config.consolidation_budget

        if gate is None:
            rep = agent.consolidate(recent_trajectories, budget)
            return rep.update_steps_used

        if (
            isinstance(agent, LocalModelAgent)
            and isinstance(agent._consolidate_fn, MLXLoRAConsolidator)
        ):
            consolidator = agent._consolidate_fn
            coordinator = PromotionCoordinator(
                ledger=consolidator.ledger,
                gate=gate,
                build_agent_for_ref=lambda ref: agent.clone_with_policy_ref(ref, frozen=True),
            )
            outcome = coordinator.run_update(
                recent_trajectories,
                budget,
                stage_fn=lambda trajs, b, parent_ref: consolidator.stage_candidate(
                    trajs, b, parent_ref=parent_ref
                ),
                on_promoted=lambda ref: agent.set_policy_ref(ref),
            )
            if outcome.gate_decision is not None or not outcome.consolidation_report.parameters_updated:
                gate_decisions.append({"agent_id": aid, **outcome.to_dict()})
            return outcome.consolidation_report.update_steps_used

        candidate = copy.deepcopy(agent)
        rep = candidate.consolidate(recent_trajectories, budget)
        if not rep.parameters_updated:
            return rep.update_steps_used
        decision = gate.evaluate(agent.clone_frozen(), candidate.clone_frozen())
        gate_decisions.append({"agent_id": aid, "promoted": decision.accepted, **decision.to_dict()})
        if decision.accepted:
            live_agents[aid] = candidate
        return rep.update_steps_used
