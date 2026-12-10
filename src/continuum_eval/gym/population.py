"""Mixed self-play, historical fictitious self-play, and scripted partner pool for RL training."""

from __future__ import annotations

import random
from dataclasses import dataclass

from continuum_eval.agent import Agent
from continuum_eval.envs import make_env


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
    ) -> None:
        self.env_name = env_name
        self.config = config or PartnerPoolConfig()
        self._rng = random.Random(seed)
        self._snapshots: list[tuple[str, Agent]] = []
        self._env_factory_probe = make_env(env_name)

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
