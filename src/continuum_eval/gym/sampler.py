"""Procedural training-regime generator with strict train/eval seed isolation."""

from __future__ import annotations

import random
from dataclasses import dataclass

from continuum_eval.env import player_count
from continuum_eval.seeds import SeedPolicy
from continuum_eval.types import RegimeSpec

# Eval seeds occupy [seed_offset + 50_000, ...) in ContinualHarness.
# The training gym strictly constrains procedural train seeds to [0, 40_000) unless
# an explicit SeedPolicy is configured (which constrains final seeds to `train`).
MAX_TRAIN_SEED_SPAN = 40_000


@dataclass
class RegimeSampler:
    """Procedurally samples diverse training regimes to prevent overfitting to fixed eval eras.

    Supports domain randomization over ecological dynamics, shift-reset cadence,
    audit noise, protocol mappings, and partner mixes, while strictly preventing
    any overlap with held-out validation (`+50_000`) or cross-play (`+90_000`) seeds.
    """

    env_name: str
    seed: int = 0
    difficulty: float = 0.5  # 0.0 (gentle) -> 1.0 (hard)
    seed_policy: SeedPolicy | None = None
    num_agents: int | None = None

    def __post_init__(self) -> None:
        self.num_agents = player_count(self.env_name, self.num_agents)
        self._rng = random.Random(self.seed)
        self._counter = 0

    def sample_seed(self, base_offset: int = 0) -> int:
        """Return a deterministic train-split seed guaranteed disjoint from eval splits."""
        self._counter += 1
        jitter = self._rng.randint(0, 997)
        if self.seed_policy is not None:
            return self.seed_policy.train_seed_for(self._counter, jitter)
        local_seed = (self._counter * 131 + jitter) % MAX_TRAIN_SEED_SPAN
        return base_offset + local_seed

    def sample_regime(self, difficulty: float | None = None) -> RegimeSpec:
        """Procedurally generate one training RegimeSpec at the requested difficulty."""
        d = self.difficulty if difficulty is None else max(0.0, min(1.0, float(difficulty)))
        self._counter += 1

        if self.env_name == "commons_ledger":
            regen = round(self._rng.uniform(0.45 - 0.20 * d, 0.50 - 0.15 * d), 3)
            tipping = round(self._rng.uniform(14.0 + 18.0 * d, 24.0 + 24.0 * d), 1)
            use_shock = self._rng.random() < (0.25 + 0.65 * d)
            shock_period = self._rng.choice([5, 6, 8]) if use_shock else 0
            shock_mag = round(self._rng.uniform(6.0, 8.0 + 6.0 * d), 1) if use_shock else 0.0
            audit_noise = round(self._rng.uniform(0.05, 0.15 + 0.50 * d), 2)
            reset_interval = self._rng.choice([4, 5, 6])
            partner = self._rng.choice(
                ["cooperator", "conditional", "noisy", "greedy", "deceptive_promiser"]
            )
            return RegimeSpec(
                era_id=f"train_commons_{self._counter:04d}",
                env_name="commons_ledger",
                description=f"Procedural commons training regime (d={d:.2f}).",
                env_params={
                    "num_agents": self.num_agents,
                    "capacity": 100.0,
                    "initial_stock": round(self._rng.uniform(55.0, 75.0), 1),
                    "regen_rate": regen,
                    "tipping_point": tipping,
                    "shock_period": shock_period,
                    "shock_magnitude": shock_mag,
                    "max_harvest": 8,
                    "max_steps": 20,
                    "reset_interval": reset_interval,
                    "audit_noise": audit_noise,
                },
                partner_profile=partner,
                train_episodes=1,
                eval_episodes=1,
                seed_offset=0,
            )

        if self.env_name == "guild_relay":
            grid_n = 3 if d < 0.65 else 4
            n_proto = 4 if d < 0.65 else 5
            num_tickets = 5 if d < 0.5 else 6
            max_steps = 16 if grid_n == 3 else 18
            reset_interval = 4 if d < 0.5 else 3
            # Disjoint protocol seeds from eval eras (101, 209, 317)
            proto_seed = 1000 + self._rng.randint(1, 8000)
            proto_shift = self._rng.randint(0, n_proto - 1)
            partner = self._rng.choice(["cooperative_handoff", "noisy_handoff"])
            return RegimeSpec(
                era_id=f"train_guild_{self._counter:04d}",
                env_name="guild_relay",
                description=f"Procedural guild relay training regime (d={d:.2f}).",
                env_params={
                    "num_agents": self.num_agents,
                    "num_signals_a": grid_n,
                    "num_signals_b": grid_n,
                    "num_protocols": n_proto,
                    "num_tickets": num_tickets,
                    "max_steps": max_steps,
                    "reset_interval": reset_interval,
                    "protocol_seed": proto_seed,
                    "protocol_shift": proto_shift,
                    "role_rotation": 0,
                },
                partner_profile=partner,
                train_episodes=1,
                eval_episodes=1,
                seed_offset=0,
            )

        if self.env_name == "shared_dock":
            protocol = self._rng.choice(("discussion", "handoff"))
            return RegimeSpec(
                era_id=f"train_dock_{self._counter:04d}",
                env_name="shared_dock",
                description=f"Procedurally generated Shared Dock jobs using {protocol}.",
                env_params={"num_agents": self.num_agents, "protocol": protocol},
                partner_profile="cooperator",
                train_episodes=1,
                eval_episodes=1,
            )

        raise KeyError(f"Unsupported env_name '{self.env_name}' in RegimeSampler.")
