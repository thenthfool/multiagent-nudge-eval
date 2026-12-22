"""Gymnasium / PettingZoo-compatible Multi-Agent Training Gym with scratchpads & context resets."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from typing import Any

from continuum_eval.agent import Agent
from continuum_eval.env import seat_ids
from continuum_eval.envs import make_env
from continuum_eval.gym.population import PartnerAssignment, PartnerPool
from continuum_eval.gym.sampler import MAX_TRAIN_SEED_SPAN, RegimeSampler
from continuum_eval.seeds import SeedPolicy
from continuum_eval.storage import PersistentStore
from continuum_eval.types import AgentTurn, Observation, RegimeSpec, StorageBudget


@dataclass
class GymConfig:
    """Configuration for MultiAgentTrainingGym."""

    env_name: str = "commons_ledger"
    private_budget: StorageBudget = field(
        default_factory=lambda: StorageBudget(
            max_bytes=2048,
            max_entries=24,
            max_pins=6,
            eviction_policy="lru_unpinned",
            persistence_scope="episode",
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
    enforce_train_seed_guard: bool = True
    hygiene_penalty_weight: float = 0.05
    difficulty: float = 0.5
    seed: int = 0
    seed_policy: SeedPolicy | None = None
    num_agents: int | None = None


class MultiAgentTrainingGym:
    """Stateful multi-agent training gym supporting synchronized multi-agent AND focal-agent RL.

    Features:
    - Clean `reset(seed, regime)` / `step(turns)` loop (PettingZoo-compatible semantics)
    - Optional focal-agent stepping (`step_focal(turn)`) against a live `PartnerPool`
      so standard single-agent RL loops (GRPO, PPO, REINFORCE) train multi-agent policies seamlessly
    - Bounded private scratchpads + shared persistent board + mid-episode `context_reset`
    - Strict train-seed isolation guard (blocks accidental overlap with held-out eval seeds)
    """

    def __init__(
        self,
        config: GymConfig | None = None,
        *,
        partner_pool: PartnerPool | None = None,
        sampler: RegimeSampler | None = None,
    ) -> None:
        self.config = config or GymConfig()
        self.env = make_env(self.config.env_name)
        self.sampler = sampler or RegimeSampler(
            env_name=self.config.env_name,
            seed=self.config.seed,
            difficulty=self.config.difficulty,
            seed_policy=self.config.seed_policy,
            num_agents=self.config.num_agents,
        )
        self.partner_pool = partner_pool or PartnerPool(
            env_name=self.config.env_name,
            seed=self.config.seed + 17,
        )
        if self.partner_pool.env_name != self.config.env_name:
            raise ValueError("partner pool environment must match the gym environment")

        self.private_stores: dict[str, PersistentStore] = {}
        self.shared_store = PersistentStore("gym_shared", self.config.shared_budget)
        self._current_regime: RegimeSpec | None = None
        self._current_obs: dict[str, Observation] = {}
        self._active_partners: dict[str, Agent] = {}
        self._partner_labels: dict[str, str] = {}
        self._partner_assignments: dict[str, PartnerAssignment] = {}
        self._focal_id: str = "agent_0"
        self._episode_count: int = 0
        self._done: bool = True

    @property
    def current_regime(self) -> RegimeSpec | None:
        return self._current_regime

    @property
    def partner_labels(self) -> dict[str, str]:
        return dict(self._partner_labels)

    @property
    def partner_assignments(self) -> dict[str, PartnerAssignment]:
        return dict(self._partner_assignments)

    def _validate_train_seed(self, seed: int, regime: RegimeSpec) -> None:
        if not self.config.enforce_train_seed_guard:
            return
        if self.config.seed_policy is not None:
            self.config.seed_policy.assert_in_band("train", seed)
            return
        rel = seed - regime.seed_offset
        if rel >= MAX_TRAIN_SEED_SPAN:
            raise ValueError(
                f"Train seed guard violation: seed={seed} (offset={regime.seed_offset}, rel={rel}) "
                f"encroaches on held-out eval seed band (>= +{MAX_TRAIN_SEED_SPAN})."
            )

    def reset(
        self,
        *,
        seed: int | None = None,
        regime: RegimeSpec | None = None,
        era_index: int = 0,
        difficulty: float | None = None,
        focal_agent: Agent | None = None,
        focal_id: str = "agent_0",
        fixed_partners: Mapping[str, str] | None = None,
    ) -> dict[str, Observation]:
        """Reset the gym for a new training episode.

        If `focal_agent` is provided, non-focal seats are populated automatically
        from `self.partner_pool` so `step_focal(turn)` can be used directly. With
        registered members, `fixed_partners` may pin policy IDs by partner seat.
        """
        chosen_regime = regime or self.sampler.sample_regime(difficulty=difficulty)
        chosen_seed = self.sampler.sample_seed(chosen_regime.seed_offset) if seed is None else seed
        self._validate_train_seed(chosen_seed, chosen_regime)
        if chosen_regime.env_name != self.config.env_name:
            raise ValueError("regime environment must match the gym environment")
        agent_ids = seat_ids(chosen_regime)
        if self.config.num_agents is not None and self.config.num_agents != len(agent_ids):
            raise ValueError("regime player count must match GymConfig.num_agents")
        registered = focal_agent is not None and self.partner_pool.has_registered_members
        if fixed_partners is not None and not registered:
            raise ValueError("fixed_partners requires a focal agent and a registered partner pool")

        self._episode_count += 1
        self._current_regime = chosen_regime
        self._focal_id = focal_id
        self._done = True

        private_stores = self.private_stores if set(self.private_stores) == set(agent_ids) else {}
        fresh_seats = set(self._partner_assignments)
        if registered:
            fresh_seats.update(aid for aid in agent_ids if aid != focal_id)
        self.private_stores = {}
        for aid in agent_ids:
            if aid in fresh_seats:
                store = PersistentStore(f"gym_priv_{aid}_episode_{self._episode_count}", self.config.private_budget)
            elif aid in private_stores:
                store = private_stores[aid]
                store.on_boundary("episode")
            else:
                store = PersistentStore(f"gym_priv_{aid}", self.config.private_budget)
            self.private_stores[aid] = store
        self.shared_store.on_boundary("episode")

        obs = self.env.reset(
            seed=chosen_seed,
            regime=chosen_regime,
            era_index=era_index,
            episode_index=self._episode_count,
            private_stores=self.private_stores,
            shared_store=self.shared_store,
        )
        self._current_obs = obs

        # Populate partner seats if running in focal-agent RL mode.
        self._active_partners = {}
        self._partner_labels = {}
        self._partner_assignments = {}
        if focal_agent is not None:
            if focal_id not in obs:
                raise ValueError(f"unknown focal seat {focal_id!r} for {chosen_regime.env_name}")
            roles = self.env.seat_roles()
            if registered:
                roster = self.partner_pool.resolve_roster(
                    {aid: role for aid, role in roles.items() if aid != focal_id},
                    chosen_seed, fixed=fixed_partners,
                )
                self._active_partners = self.partner_pool.open_roster(roster, focal_agent=focal_agent)
                self._partner_assignments = roster
                self._partner_labels = {aid: assignment.policy_id for aid, assignment in roster.items()}
            else:
                self._active_partners, self._partner_labels = self.partner_pool.sample_partners(
                    focal_agent=focal_agent,
                    partner_ids=[aid for aid in obs if aid != focal_id],
                    episode_seed=chosen_seed,
                )
            for pid, p_agent in self._active_partners.items():
                p_agent.reset_episode(
                    pid,
                    {
                        "env_name": chosen_regime.env_name,
                        "era_id": chosen_regime.era_id,
                        "era_index": era_index,
                        "episode_index": self._episode_count,
                        "seed": chosen_seed,
                        "split": "train",
                    },
                )

        self._done = False
        return obs

    def step(
        self,
        turns: dict[str, AgentTurn],
    ) -> tuple[
        dict[str, Observation],
        dict[str, float],
        dict[str, bool],
        dict[str, bool],
        dict[str, dict[str, Any]],
    ]:
        """Synchronized multi-agent step returning (obs, rewards, terminateds, truncateds, infos)."""
        if self._done:
            raise RuntimeError("Call reset() before stepping a finished MultiAgentTrainingGym episode.")

        prev_rejected = {
            aid: self.private_stores[aid].telemetry.rejected_writes for aid in self.env.agent_ids()
        }
        next_obs, rewards, done, infos, context_reset = self.env.step(
            turns, self.private_stores, self.shared_store
        )

        # Mild verifiable shaping penalty for scratchpad budget violations during training.
        if self.config.hygiene_penalty_weight > 0.0:
            for aid in self.env.agent_ids():
                delta_rej = self.private_stores[aid].telemetry.rejected_writes - prev_rejected[aid]
                if delta_rej > 0:
                    rewards[aid] -= self.config.hygiene_penalty_weight * delta_rej

        self._current_obs = next_obs
        self._done = done

        if context_reset:
            for pid, p_agent in self._active_partners.items():
                p_agent.on_context_reset(reason="shift_handoff", step=next_obs[pid].step)
            for info in infos.values():
                info["context_reset"] = True

        max_steps = int(self._current_regime.env_params.get("max_steps", 24)) if self._current_regime else 24
        hit_horizon = done and next_obs[self.env.agent_ids()[0]].step >= max_steps
        terminateds = {aid: bool(done and not hit_horizon) for aid in self.env.agent_ids()}
        truncateds = {aid: bool(done and hit_horizon) for aid in self.env.agent_ids()}

        if done:
            ep_metrics = self.env.episode_metrics()
            for aid in self.env.agent_ids():
                infos[aid]["episode_metrics"] = ep_metrics
                infos[aid]["partner_labels"] = dict(self._partner_labels)
                if self._partner_assignments:
                    infos[aid]["partner_assignments"] = {
                        seat: asdict(assignment) for seat, assignment in self._partner_assignments.items()
                    }

        return next_obs, rewards, terminateds, truncateds, infos

    def step_focal(
        self,
        focal_turn: AgentTurn | None = None,
    ) -> tuple[Observation, float, bool, bool, dict[str, Any]]:
        """Single-agent Gymnasium-style step for the focal seat against active PartnerPool agents."""
        if not self._active_partners:
            raise RuntimeError("step_focal() requires passing focal_agent=... to reset().")
        if self._done:
            raise RuntimeError("Call reset() before stepping a finished MultiAgentTrainingGym episode.")
        if not self._current_obs[self._focal_id].available_actions:
            focal_turn = AgentTurn(action={})
        if focal_turn is None:
            raise ValueError("an active focal seat requires a turn")
        turns = {self._focal_id: focal_turn}
        for pid, p_agent in self._active_partners.items():
            partner_obs = self._current_obs[pid]
            turns[pid] = (
                p_agent.act(partner_obs, self.private_stores[pid], self.shared_store)
                if partner_obs.available_actions else AgentTurn(action={})
            )
        obs, rewards, terminateds, truncateds, infos = self.step(turns)
        return (
            obs[self._focal_id],
            rewards[self._focal_id],
            terminateds[self._focal_id],
            truncateds[self._focal_id],
            infos[self._focal_id],
        )

    def episode_metrics(self) -> dict[str, float]:
        return self.env.episode_metrics()
