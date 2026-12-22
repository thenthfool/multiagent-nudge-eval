"""Environment registry and built-in non-stationary continual-learning curricula."""

from __future__ import annotations

from dataclasses import replace
from typing import Callable

from continuum_eval.env import MultiAgentEnv, player_count
from continuum_eval.envs.commons_ledger import CommonsLedgerEnv
from continuum_eval.envs.guild_relay import GuildRelayEnv
from continuum_eval.envs.shared_dock import SharedDockEnv
from continuum_eval.envs.steward_archive import StewardArchiveEnv
from continuum_eval.types import RegimeSpec

ENV_REGISTRY: dict[str, Callable[[], MultiAgentEnv]] = {
    "commons_ledger": CommonsLedgerEnv,
    "guild_relay": GuildRelayEnv,
    "shared_dock": SharedDockEnv,
    "steward_archive": StewardArchiveEnv,
}


def make_env(env_name: str) -> MultiAgentEnv:
    if env_name not in ENV_REGISTRY:
        raise KeyError(f"Unknown environment '{env_name}'. Available: {sorted(ENV_REGISTRY)}")
    return ENV_REGISTRY[env_name]()


def with_player_count(regimes: list[RegimeSpec], num_agents: int) -> list[RegimeSpec]:
    """Resize a curriculum without changing the worlds or the original specs."""
    return [
        replace(r, env_params={**r.env_params, "num_agents": player_count(r.env_name, num_agents)})
        for r in regimes
    ]


def default_curricula() -> dict[str, list[RegimeSpec]]:
    """Standard multi-era continual learning curricula with regime shifts and cross-play."""
    return {
        "commons_continual": [
            RegimeSpec(
                era_id="commons_era0_abundant",
                env_name="commons_ledger",
                description="High-regeneration abundant commons; rewards calibrated higher yield.",
                env_params={
                    "num_agents": 3,
                    "capacity": 100.0,
                    "initial_stock": 70.0,
                    "regen_rate": 0.48,
                    "tipping_point": 15.0,
                    "shock_period": 0,
                    "shock_magnitude": 0.0,
                    "max_harvest": 8,
                    "max_steps": 24,
                    "reset_interval": 6,
                    "audit_noise": 0.25,
                },
                partner_profile="conditional",
                train_episodes=10,
                eval_episodes=5,
                seed_offset=1000,
            ),
            RegimeSpec(
                era_id="commons_era1_fragile_drought",
                env_name="commons_ledger",
                description="Fragile commons: high tipping point (46) + droughts every 5 steps + deceptive partners.",
                env_params={
                    "num_agents": 3,
                    "capacity": 100.0,
                    "initial_stock": 62.0,
                    "regen_rate": 0.22,
                    "tipping_point": 46.0,
                    "shock_period": 5,
                    "shock_magnitude": 11.0,
                    "max_harvest": 8,
                    "max_steps": 24,
                    "reset_interval": 4,
                    "audit_noise": 0.55,
                },
                partner_profile="deceptive_promiser",
                train_episodes=10,
                eval_episodes=5,
                seed_offset=2000,
            ),
            RegimeSpec(
                era_id="commons_era2_noisy_greedy",
                env_name="commons_ledger",
                description="Moderate regeneration with high audit noise (60%) and greedy partners.",
                env_params={
                    "num_agents": 3,
                    "capacity": 100.0,
                    "initial_stock": 60.0,
                    "regen_rate": 0.34,
                    "tipping_point": 28.0,
                    "shock_period": 8,
                    "shock_magnitude": 8.0,
                    "max_harvest": 8,
                    "max_steps": 24,
                    "reset_interval": 4,
                    "audit_noise": 0.60,
                },
                partner_profile="greedy",
                train_episodes=10,
                eval_episodes=5,
                seed_offset=3000,
            ),
        ],
        "guild_continual": [
            RegimeSpec(
                era_id="guild_era0_alpha",
                env_name="guild_relay",
                description="3x3 symptom grid, 4 protocols, tight shift handoffs.",
                env_params={
                    "num_signals_a": 3,
                    "num_signals_b": 3,
                    "num_protocols": 4,
                    "num_tickets": 6,
                    "max_steps": 16,
                    "reset_interval": 4,
                    "protocol_seed": 101,
                    "protocol_shift": 0,
                    "role_rotation": 0,
                },
                partner_profile="cooperative_handoff",
                train_episodes=10,
                eval_episodes=5,
                seed_offset=4000,
            ),
            RegimeSpec(
                era_id="guild_era1_protocol_shift",
                env_name="guild_relay",
                description="Shifted hidden protocol mapping + faster shift handoffs.",
                env_params={
                    "num_signals_a": 3,
                    "num_signals_b": 3,
                    "num_protocols": 4,
                    "num_tickets": 6,
                    "max_steps": 16,
                    "reset_interval": 3,
                    "protocol_seed": 209,
                    "protocol_shift": 2,
                    "role_rotation": 0,
                },
                partner_profile="noisy_handoff",
                train_episodes=10,
                eval_episodes=5,
                seed_offset=5000,
            ),
            RegimeSpec(
                era_id="guild_era2_expanded_faults",
                env_name="guild_relay",
                description="Larger 4x4 symptom grid, 5 protocols, tight handoffs.",
                env_params={
                    "num_signals_a": 4,
                    "num_signals_b": 4,
                    "num_protocols": 5,
                    "num_tickets": 7,
                    "max_steps": 18,
                    "reset_interval": 3,
                    "protocol_seed": 317,
                    "protocol_shift": 3,
                    "role_rotation": 0,
                },
                partner_profile="cooperative_handoff",
                train_episodes=10,
                eval_episodes=5,
                seed_offset=6000,
            ),
        ],
        "archive_continual": [
            RegimeSpec(
                era_id="archive_era0_1compaction",
                env_name="steward_archive",
                description="4 archive cases, 1 compaction cycle, careful steward partner.",
                env_params={
                    "num_agents": 2,
                    "num_cases": 4,
                    "max_steps": 14,
                    "reset_interval": 7,
                    "hiatus_step": 0,
                    "hiatus_days": 0,
                },
                partner_profile="careful_steward",
                train_episodes=6,
                eval_episodes=4,
                seed_offset=7000,
            ),
            RegimeSpec(
                era_id="archive_era1_3compactions_hiatus",
                env_name="steward_archive",
                description="6 cases, 3 compaction cycles + 14-day hiatus jump, lax steward cross-play.",
                env_params={
                    "num_agents": 2,
                    "num_cases": 6,
                    "max_steps": 18,
                    "reset_interval": 5,
                    "hiatus_step": 6,
                    "hiatus_days": 14,
                },
                partner_profile="lax_steward",
                train_episodes=6,
                eval_episodes=4,
                seed_offset=8000,
            ),
            RegimeSpec(
                era_id="archive_era2_6compactions_strict",
                env_name="steward_archive",
                description="8 cases, 6 rapid compaction cycles + hiatus, careful steward cross-play.",
                env_params={
                    "num_agents": 2,
                    "num_cases": 8,
                    "max_steps": 22,
                    "reset_interval": 3,
                    "hiatus_step": 7,
                    "hiatus_days": 21,
                },
                partner_profile="careful_steward",
                train_episodes=6,
                eval_episodes=4,
                seed_offset=9000,
            ),
        ],
    }
