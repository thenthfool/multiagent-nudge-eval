"""Mixed self-play, historical fictitious self-play, and scripted partner pool for RL training."""

from __future__ import annotations

import hashlib
import json
import math
import random
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass

from continuum_eval.agent import Agent
from continuum_eval.envs import make_env


@dataclass(frozen=True)
class PartnerSpec:
    """Versioned policy ID and factory for a fresh partner session."""

    policy_id: str
    factory: Callable[[int], Agent]
    roles: frozenset[str] | None = None
    weight: float = 1.0

    def __post_init__(self) -> None:
        if not isinstance(self.policy_id, str) or not self.policy_id or not callable(self.factory):
            raise ValueError("a partner requires a policy ID and a callable factory")
        if self.roles is not None:
            roles = frozenset(self.roles)
            if isinstance(self.roles, str) or not roles or not all(isinstance(role, str) and role for role in roles):
                raise ValueError("partner roles must be a nonempty collection of role names")
            object.__setattr__(self, "roles", roles)
        if not math.isfinite(self.weight) or self.weight <= 0:
            raise ValueError("partner weight must be positive and finite")

    def supports(self, role: str) -> bool:
        return self.roles is None or role in self.roles


@dataclass(frozen=True)
class PartnerAssignment:
    role: str
    policy_id: str
    seed: int


@dataclass
class PartnerPoolConfig:
    """Sampling weights for multi-agent training partners (anti-collusion league)."""

    self_play_prob: float = 0.45
    historical_prob: float = 0.25
    scripted_prob: float = 0.30
    max_snapshots: int = 12


class PartnerPool:
    """Maintains a diverse partner league so RL agents cannot overfit to self-play conventions.

    Mixes:
    - Live self-play copies of the focal policy
    - Frozen historical checkpoints (fictitious self-play)
    - Scripted environment partner archetypes (cooperative, conditional, greedy, deceptive, noisy)
    """

    DEFAULT_SCRIPTED: dict[str, tuple[str, ...]] = {
        "commons_ledger": ("cooperator", "conditional", "noisy", "greedy", "deceptive_promiser"),
        "guild_relay": ("cooperative_handoff", "noisy_handoff"),
    }

    def __init__(
        self,
        env_name: str,
        config: PartnerPoolConfig | None = None,
        seed: int = 0,
        *,
        members: Iterable[PartnerSpec] = (),
    ) -> None:
        self.env_name = env_name
        self.config = config or PartnerPoolConfig()
        self.seed = seed
        self._rng = random.Random(seed)
        self._snapshots: list[tuple[str, Agent]] = []
        self._env_factory_probe = make_env(env_name)
        self._members: dict[str, PartnerSpec] = {}
        for member in members:
            if member.policy_id in self._members:
                raise ValueError(f"duplicate partner policy ID {member.policy_id!r}")
            self._members[member.policy_id] = member

    @property
    def has_registered_members(self) -> bool:
        return bool(self._members)

    def _seat_seed(self, episode_seed: int, seat: str, role: str, purpose: str) -> int:
        key = json.dumps((self.seed, self.env_name, episode_seed, seat, role, purpose)).encode("utf-8")
        return int.from_bytes(hashlib.sha256(key).digest()[:4])

    def resolve_roster(
        self,
        seat_roles: Mapping[str, str],
        episode_seed: int,
        *,
        fixed: Mapping[str, str] | None = None,
    ) -> dict[str, PartnerAssignment]:
        """Resolve registered partners without opening a model or advancing global RNG state."""
        fixed = fixed or {}
        extra_seats = fixed.keys() - seat_roles.keys()
        if extra_seats:
            raise ValueError(f"fixed partners name non-partner seats: {sorted(extra_seats)}")

        roster = {}
        for seat, role in seat_roles.items():
            if seat in fixed:
                member = self._members.get(fixed[seat])
                if member is None or not member.supports(role):
                    raise ValueError(f"policy {fixed[seat]!r} is not registered for {seat} ({role})")
            else:
                eligible = [self._members[key] for key in sorted(self._members) if self._members[key].supports(role)]
                if not eligible:
                    raise ValueError(f"no registered partner for {seat} ({role})")
                rng = random.Random(self._seat_seed(episode_seed, seat, role, "selection"))
                weight_scale = max(spec.weight for spec in eligible)
                member, = rng.choices(eligible, weights=[spec.weight / weight_scale for spec in eligible])
            roster[seat] = PartnerAssignment(role, member.policy_id, self._seat_seed(episode_seed, seat, role, "policy"))
        return roster

    def open_roster(
        self,
        roster: Mapping[str, PartnerAssignment],
        *,
        focal_agent: Agent | None = None,
    ) -> dict[str, Agent]:
        """Open one independent frozen agent per seat from a resolved roster."""
        partners = {}
        for seat, assignment in roster.items():
            member = self._members.get(assignment.policy_id)
            if member is None or not member.supports(assignment.role):
                raise ValueError(f"policy {assignment.policy_id!r} is not registered for {seat} ({assignment.role})")
            partner = member.factory(assignment.seed)
            if not isinstance(partner, Agent):
                raise TypeError(f"partner {assignment.policy_id!r} did not return an Agent")
            partners[seat] = partner
        if len({id(agent) for agent in partners.values()}) != len(partners) or any(
            agent is focal_agent for agent in partners.values()
        ):
            raise ValueError("partner factories must return independent agent instances")
        for partner in partners.values():
            partner.frozen = True
        return partners

    def add_snapshot(self, label: str, agent: Agent) -> None:
        """Archive a frozen checkpoint into the historical fictitious self-play pool."""
        frozen = agent.clone_frozen()
        frozen.frozen = True
        self._snapshots.append((label, frozen))
        if len(self._snapshots) > self.config.max_snapshots:
            self._snapshots = self._snapshots[-self.config.max_snapshots :]

    @property
    def num_snapshots(self) -> int:
        return len(self._snapshots)

    def sample_partners(
        self,
        focal_agent: Agent,
        partner_ids: list[str],
        episode_seed: int,
    ) -> tuple[dict[str, Agent], dict[str, str]]:
        """Sample a partner policy for each non-focal agent slot."""
        if self.has_registered_members:
            raise ValueError("use resolve_roster() and open_roster() with a registered pool")
        partners: dict[str, Agent] = {}
        labels: dict[str, str] = {}
        scripted_choices = self.DEFAULT_SCRIPTED.get(self.env_name, ("cooperator",))

        for idx, pid in enumerate(partner_ids):
            r = self._rng.random()
            p_self = self.config.self_play_prob
            p_hist = self.config.historical_prob if self._snapshots else 0.0
            p_scr = self.config.scripted_prob
            total = max(1e-9, p_self + p_hist + p_scr)
            r_norm = r * total

            if r_norm < p_self:
                clone = focal_agent.clone_frozen()
                clone.frozen = True
                partners[pid] = clone
                labels[pid] = "self_play"
            elif r_norm < p_self + p_hist and self._snapshots:
                snap_label, snap_agent = self._rng.choice(self._snapshots)
                clone = snap_agent.clone_frozen()
                clone.frozen = True
                partners[pid] = clone
                labels[pid] = f"historical:{snap_label}"
            else:
                archetype = self._rng.choice(scripted_choices)
                partner = self._env_factory_probe.make_scripted_partner(
                    archetype, seed=episode_seed + (idx + 1) * 37
                )
                partner.frozen = True
                partners[pid] = partner
                labels[pid] = f"scripted:{archetype}"

        return partners, labels
