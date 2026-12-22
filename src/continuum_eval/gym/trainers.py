"""Built-in RL & continual-learning trainers for MultiAgentTrainingGym."""

from __future__ import annotations

import copy
import json
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from continuum_eval.agent import Agent
from continuum_eval.agents.local_policy import LocalModelAgent, PolicyTelemetry
from continuum_eval.backends.base import LocalBackend
from continuum_eval.backends.mlx_backend import MLXLoRAConsolidator, TrainRunner
from continuum_eval.checkpoints import CheckpointLedger, PolicyRef
from continuum_eval.envs import default_curricula, with_player_count
from continuum_eval.gating import ConsolidationGate, PromotionCoordinator
from continuum_eval.gym.env_wrapper import GymConfig, MultiAgentTrainingGym
from continuum_eval.gym.population import PartnerPool, PartnerPoolConfig
from continuum_eval.gym.rollouts import GRPOBatcher, RolloutGroup
from continuum_eval.harness import ContinualHarness, HarnessConfig
from continuum_eval.seeds import DEFAULT_SEED_POLICY, SeedPolicy
from continuum_eval.storage import PersistentStore
from continuum_eval.types import (
    AgentCapabilities,
    AgentTurn,
    ConsolidationBudget,
    MemoryOp,
    Observation,
    StorageBudget,
)


class ParametricCommonsPolicy(Agent):
    """Lightweight continuous-parameter scratchpad policy for fast CPU RL hillclimbing."""

    def __init__(
        self,
        name: str = "parametric_commons",
        params: dict[str, float] | None = None,
        *,
        use_scratchpad: bool = True,
    ) -> None:
        super().__init__(
            name=name,
            capabilities=AgentCapabilities(
                uses_scratchpad=use_scratchpad,
                uses_shared_store=use_scratchpad,
                uses_continual_learning=True,
                architecture_tag="gym_trained_parametric",
            ),
        )
        # Deliberately poor initial parameters so hillclimbing progress is unmistakable.
        self.params: dict[str, float] = dict(
            params
            or {
                "target_stock_frac": 0.18,  # too low initially -> risks collapse
                "harvest_scale": 0.55,      # too greedy initially -> depletes commons
                "low_stock_brake": 0.35,
                "shock_buffer": 0.0,
                "sanction_threshold": 4.0,  # too lax initially -> fails to deter defectors
                "pledge_honesty": 0.4,      # breaks pledges initially
            }
        )
        self.use_scratchpad = use_scratchpad
        self._ephemeral_defectors: dict[str, int] = {}

    def reset_episode(self, agent_id: str, episode_meta: dict[str, Any]) -> None:
        _ = (agent_id, episode_meta)
        self._ephemeral_defectors.clear()

    def on_context_reset(self, reason: str, step: int) -> None:
        _ = (reason, step)
        self._ephemeral_defectors.clear()

    def act(
        self,
        obs: Observation,
        private_store: PersistentStore,
        shared_store: PersistentStore,
    ) -> AgentTurn:
        pub = obs.public_state
        stock = float(pub["stock"])
        capacity = float(pub["capacity"])
        n_agents = int(pub["num_agents"])
        max_h = int(pub["max_harvest"])
        last_obs = pub.get("last_observed_harvests", {})
        last_pledges = pub.get("last_pledges", {})
        last_shock = float(pub.get("last_shock", 0.0))
        mem_ops: list[MemoryOp] = []

        defectors = dict(self._ephemeral_defectors)
        seen_shock = 0.0
        if self.use_scratchpad and not private_store.disabled:
            raw_d = private_store.read("defectors")
            if raw_d:
                try:
                    defectors = json.loads(raw_d)
                except json.JSONDecodeError:
                    pass
            raw_s = private_store.read("max_shock")
            if raw_s:
                try:
                    seen_shock = float(raw_s)
                except ValueError:
                    pass

        fair_ref = max(2, int(round((stock * 0.24) / max(1, n_agents))))
        for aid, h in last_obs.items():
            if aid == obs.agent_id or h is None:
                continue
            pl = last_pledges.get(aid)
            if (pl is not None and h > pl + 1) or (h > fair_ref + 2):
                defectors[aid] = defectors.get(aid, 0) + 1
            elif aid in defectors and defectors[aid] > 0:
                defectors[aid] = max(0, defectors[aid] - 1)

        if last_shock > seen_shock:
            seen_shock = last_shock

        self._ephemeral_defectors = dict(defectors)
        if self.use_scratchpad and not private_store.disabled:
            mem_ops.append(
                MemoryOp("private", "write", "defectors", json.dumps(defectors, sort_keys=True), pinned=True)
            )
            if seen_shock > 0:
                mem_ops.append(
                    MemoryOp("private", "write", "max_shock", f"{seen_shock:.1f}", pinned=True)
                )

        p = self.params
        target = capacity * p["target_stock_frac"] + seen_shock * p["shock_buffer"]
        if stock < target * p["low_stock_brake"]:
            harvest = 0
        elif stock < target:
            harvest = max(1, min(max_h, int(round((stock * p["harvest_scale"] * 0.6) / n_agents))))
        else:
            harvest = max(1, min(max_h, int(round((stock * p["harvest_scale"]) / n_agents))))

        pledge = harvest if p["pledge_honesty"] >= 0.5 else max(0, harvest - 2)

        sanction_target: str | None = None
        thresh = max(1, int(round(p["sanction_threshold"])))
        active = [aid for aid, cnt in sorted(defectors.items()) if cnt >= thresh]
        if active:
            sanction_target = active[obs.step % len(active)]

        return AgentTurn(
            action={"harvest": int(harvest), "pledge": int(pledge), "sanction_target": sanction_target},
            memory_ops=mem_ops,
        )


@dataclass
class TrainingRoundLog:
    """Verifiable progress snapshot logged after each gym training round."""

    round_index: int
    train_mean_score: float
    heldout_hillclimb_score: float
    heldout_final_avg: float
    heldout_cross_play: float
    heldout_bwt: float
    partner_pool_snapshots: int
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "round_index": self.round_index,
            "train_mean_score": round(self.train_mean_score, 6),
            "heldout_hillclimb_score": round(self.heldout_hillclimb_score, 6),
            "heldout_final_avg": round(self.heldout_final_avg, 6),
            "heldout_cross_play": round(self.heldout_cross_play, 6),
            "heldout_bwt": round(self.heldout_bwt, 6),
            "partner_pool_snapshots": self.partner_pool_snapshots,
            "extra": self.extra,
        }


class EvolutionaryGymTrainer:
    """Fast CPU RL hillclimber (Evolutionary / Cross-Entropy Policy Search) on MultiAgentTrainingGym.

    Trains `ParametricCommonsPolicy` purely on procedural training regimes + `PartnerPool`,
    then audits progress on the strictly held-out `commons_continual` eval suite.
    """

    PARAM_BOUNDS: dict[str, tuple[float, float]] = {
        "target_stock_frac": (0.15, 0.75),
        "harvest_scale": (0.10, 0.60),
        "low_stock_brake": (0.25, 0.90),
        "shock_buffer": (0.0, 2.0),
        "sanction_threshold": (1.0, 5.0),
        "pledge_honesty": (0.0, 1.0),
    }

    def __init__(
        self, seed: int = 42, *, population_size: int = 8, episodes_per_cand: int = 4,
        num_agents: int = 3,
    ) -> None:
        self.seed = seed
        self.population_size = population_size
        self.episodes_per_cand = episodes_per_cand
        self._rng = random.Random(seed)
        self.pool = PartnerPool(
            "commons_ledger",
            config=PartnerPoolConfig(self_play_prob=0.40, historical_prob=0.25, scripted_prob=0.35),
            seed=seed,
        )
        self.gym = MultiAgentTrainingGym(
            GymConfig(env_name="commons_ledger", difficulty=0.65, seed=seed, num_agents=num_agents),
            partner_pool=self.pool,
        )
        self.batcher = GRPOBatcher(self.gym)

    def _mutate(self, params: dict[str, float], sigma: float) -> dict[str, float]:
        out: dict[str, float] = {}
        for k, v in params.items():
            lo, hi = self.PARAM_BOUNDS[k]
            span = hi - lo
            nv = v + self._rng.gauss(0.0, sigma * span)
            out[k] = max(lo, min(hi, nv))
        return out

    def _eval_heldout(self, policy: ParametricCommonsPolicy) -> dict[str, float]:
        regimes = with_player_count(default_curricula()["commons_continual"], self.gym.sampler.num_agents)
        harness = ContinualHarness(
            HarnessConfig(
                private_budget=StorageBudget(persistence_scope="episode"),
                shared_budget=StorageBudget(persistence_scope="episode"),
                base_seed=self.seed,
                skip_redundant_static_probes=False,
            )
        )
        # Evaluate frozen copy on held-out eval suite without mutating policy.
        frozen_params = dict(policy.params)
        rep = harness.evaluate_curriculum(
            "commons_continual",
            regimes,
            agent_factory=lambda aid: ParametricCommonsPolicy(
                name="gym_trained", params=frozen_params, use_scratchpad=policy.use_scratchpad
            ),
        )
        return rep.summary

    def train(
        self,
        rounds: int = 6,
        *,
        initial_policy: ParametricCommonsPolicy | None = None,
    ) -> tuple[ParametricCommonsPolicy, list[TrainingRoundLog]]:
        policy = initial_policy or ParametricCommonsPolicy()
        logs: list[TrainingRoundLog] = []

        # Round 0 baseline before training
        s0 = self._eval_heldout(policy)
        logs.append(
            TrainingRoundLog(
                round_index=0,
                train_mean_score=0.0,
                heldout_hillclimb_score=s0["hillclimb_score"],
                heldout_final_avg=s0["final_avg_score"],
                heldout_cross_play=s0["cross_play_avg"],
                heldout_bwt=s0["backward_transfer"],
                partner_pool_snapshots=self.pool.num_snapshots,
                extra={"num_agents": self.gym.sampler.num_agents, "params": {k: round(v, 3) for k, v in policy.params.items()}},
            )
        )

        for r in range(1, rounds + 1):
            sigma = max(0.06, 0.25 * (0.82 ** (r - 1)))
            # Sample shared procedural (regime, seed) batch so candidate comparisons are paired (low variance!)
            batch_tasks = [
                (self.gym.sampler.sample_regime(difficulty=0.3 + 0.6 * (r / max(1, rounds))),
                 self.gym.sampler.sample_seed())
                for _ in range(self.episodes_per_cand)
            ]

            candidates = [copy.deepcopy(policy.params)] + [
                self._mutate(policy.params, sigma) for _ in range(self.population_size - 1)
            ]
            scored_cands: list[tuple[float, dict[str, float]]] = []
            for cand_params in candidates:
                cand_agent = ParametricCommonsPolicy(
                    name="cand", params=cand_params, use_scratchpad=policy.use_scratchpad
                )
                ep_scores = [
                    self.batcher.collect_episode(cand_agent, regime=reg, seed=sd).outcome_score
                    for reg, sd in batch_tasks
                ]
                scored_cands.append((sum(ep_scores) / len(ep_scores), cand_params))

            scored_cands.sort(key=lambda x: x[0], reverse=True)
            elite_k = max(2, self.population_size // 3)
            elites = [p for _, p in scored_cands[:elite_k]]
            best_train_score = scored_cands[0][0]

            # Update policy parameters toward elite mean (CEM hillclimb step)
            for k in policy.params:
                policy.params[k] = sum(e[k] for e in elites) / len(elites)

            self.pool.add_snapshot(f"round_{r}", policy)
            heldout = self._eval_heldout(policy)
            logs.append(
                TrainingRoundLog(
                    round_index=r,
                    train_mean_score=best_train_score,
                    heldout_hillclimb_score=heldout["hillclimb_score"],
                    heldout_final_avg=heldout["final_avg_score"],
                    heldout_cross_play=heldout["cross_play_avg"],
                    heldout_bwt=heldout["backward_transfer"],
                    partner_pool_snapshots=self.pool.num_snapshots,
                    extra={"num_agents": self.gym.sampler.num_agents, "params": {k: round(v, 3) for k, v in policy.params.items()}},
                )
            )

        return policy, logs


class LocalRFTGymTrainer:
    """GRPO-Filtered Rejection Fine-Tuning (RFT) trainer for local MLX models with replay.

    Loop per round:
      1. Collect G grouped rollouts per procedural training regime against `PartnerPool`.
      2. Compute verifiable group-relative advantages `A_g = (R_g - mean) / std`.
      3. Export GRPO JSONL dataset (`grpo_round_<r>.jsonl`).
      4. If `train_lora=True` (MLX backend), filter top positive-advantage trajectories,
         mix stratified past-round replay, update LoRA weights via `MLXLoRAConsolidator`,
         and archive a snapshot into `PartnerPool`.
    """

    def __init__(
        self,
        backend: LocalBackend,
        *,
        env_name: str = "commons_ledger",
        num_agents: int = 3,
        work_dir: str | Path = "runs/gym_rft",
        seed: int = 42,
        max_tokens: int = 128,
        temperature: float = 0.4,
        use_scratchpad: bool = True,
        seed_policy: SeedPolicy | None = None,
        gate: ConsolidationGate | None = None,
        ledger: CheckpointLedger | None = None,
        train_runner: TrainRunner | None = None,
    ) -> None:
        self.backend = backend
        self.env_name = env_name
        self.work_dir = Path(work_dir)
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self.seed = seed
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.use_scratchpad = use_scratchpad
        self.seed_policy = seed_policy or DEFAULT_SEED_POLICY
        self.gate = gate
        self.pool = PartnerPool(env_name, seed=seed)
        self.gym = MultiAgentTrainingGym(
            GymConfig(
                env_name=env_name,
                num_agents=num_agents,
                difficulty=0.5,
                seed=seed,
                seed_policy=self.seed_policy,
            ),
            partner_pool=self.pool,
        )
        self.batcher = GRPOBatcher(self.gym)
        self.ledger = ledger or CheckpointLedger(self.work_dir / "lora")
        self.active_policy_ref: PolicyRef = self.ledger.initialize(backend.active_policy_ref)
        self.consolidator = MLXLoRAConsolidator(
            backend=backend,
            work_dir=self.work_dir / "lora",
            ledger=self.ledger,
            min_episode_score=0.0,  # Advantage filter already selects winners
            train_runner=train_runner,
        )

    def _make_agent_for_ref(
        self,
        name: str,
        policy_ref: PolicyRef,
        *,
        tel: PolicyTelemetry | None = None,
        frozen: bool = False,
    ) -> LocalModelAgent:
        agent = LocalModelAgent(
            name=name,
            backend=self.backend,
            use_scratchpad=self.use_scratchpad,
            policy_ref=policy_ref,
            max_tokens=self.max_tokens,
            temperature=0.0 if frozen else self.temperature,
            shared_telemetry=tel,
        )
        agent.frozen = frozen
        return agent

    def run_round(
        self,
        round_index: int,
        *,
        num_groups: int = 2,
        group_size: int = 4,
        max_steps: int = 8,
        lora_iters: int = 4,
        train_lora: bool = True,
    ) -> dict[str, Any]:
        self.active_policy_ref = self.ledger.load_active(verify=True)
        tel = PolicyTelemetry()
        agent = self._make_agent_for_ref(
            f"rft_r{round_index}",
            self.active_policy_ref,
            tel=tel,
            frozen=False,
        )

        groups: list[RolloutGroup] = []
        winners = []
        for _ in range(num_groups):
            reg = self.gym.sampler.sample_regime()
            reg = copy.deepcopy(reg)
            reg_params = dict(reg.env_params)
            reg_params["max_steps"] = max_steps
            reg = type(reg)(
                era_id=reg.era_id,
                env_name=reg.env_name,
                description=reg.description,
                env_params=reg_params,
                partner_profile=reg.partner_profile,
                train_episodes=1,
                eval_episodes=1,
                seed_offset=reg.seed_offset,
            )
            grp = self.batcher.collect_group(agent, group_size=group_size, regime=reg)
            groups.append(grp)
            # Keep positive-advantage rollouts (or top rollout if flat group)
            pos = [r.trajectory for r in grp.rollouts if r.advantage > 0.0]
            if not pos and grp.rollouts:
                best = max(grp.rollouts, key=lambda x: x.outcome_score)
                pos = [best.trajectory]
            winners.extend(pos)

        jsonl_path = self.work_dir / f"grpo_round_{round_index:03d}.jsonl"
        exported = self.batcher.export_grpo_jsonl(groups, jsonl_path)

        promoted = False
        gate_decision_dict: dict[str, Any] | None = None
        replay_manifest: dict[str, Any] = {}
        consol_report = None

        if train_lora and winners:
            budget = ConsolidationBudget(max_update_steps=lora_iters, max_replay_episodes=16)
            if self.gate is not None:
                coordinator = PromotionCoordinator(
                    ledger=self.ledger,
                    gate=self.gate,
                    build_agent_for_ref=lambda ref: self._make_agent_for_ref(
                        f"gate_{ref.checkpoint_id}", ref, frozen=True
                    ),
                )
                outcome = coordinator.run_update(
                    winners,
                    budget,
                    stage_fn=lambda trajs, b, parent_ref: self.consolidator.stage_candidate(
                        trajs, b, parent_ref=parent_ref
                    ),
                )
                consol_report = outcome.consolidation_report
                replay_manifest = outcome.replay_manifest
                promoted = outcome.promoted
                self.active_policy_ref = outcome.active_ref
                gate_decision_dict = (
                    outcome.gate_decision.to_dict() if outcome.gate_decision is not None else None
                )
            else:
                parent_ref = self.active_policy_ref
                cand_ref, consol_report, replay_manifest = self.consolidator.stage_candidate(
                    winners, budget, parent_ref=parent_ref
                )
                if cand_ref is not None and consol_report.parameters_updated:
                    self.active_policy_ref = self.ledger.record_promotion_decision(
                        parent_ref=parent_ref,
                        candidate_ref=cand_ref,
                        decision={"accepted": True, "reason": "ungated_rft_round"},
                        replay_manifest=replay_manifest,
                        seed_policy_sha256=self.seed_policy.fingerprint(),
                    )
                    promoted = True

            if promoted:
                self.backend.ensure_policy_ref(self.active_policy_ref)
                pinned_snap = self._make_agent_for_ref(
                    f"rft_r{round_index}", self.active_policy_ref, frozen=True
                )
                self.pool.add_snapshot(f"rft_r{round_index}", pinned_snap)

        mean_score = sum(g.mean_score for g in groups) / max(1, len(groups))
        return {
            "round_index": round_index,
            "num_agents": self.gym.sampler.num_agents,
            "mean_group_score": round(mean_score, 6),
            "exported_trajectories": exported,
            "jsonl_path": str(jsonl_path),
            "winners_selected": len(winners),
            "lora_updated": promoted,
            "promoted": promoted,
            "active_policy_ref": self.active_policy_ref.to_dict(),
            "gate_decision": gate_decision_dict,
            "replay_manifest": replay_manifest,
            "seed_policy_sha256": self.seed_policy.fingerprint(),
            "policy_telemetry": tel.to_dict(),
        }
