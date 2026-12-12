"""Abstract multi-agent environment interface for verifiable, hillclimbable evals."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from continuum_eval.storage import PersistentStore
from continuum_eval.types import AgentTurn, Observation, RegimeSpec


class MultiAgentEnv(ABC):
    """Deterministic, procedurally parameterized multi-agent environment."""

    name: str

    @abstractmethod
    def reset(
        self,
        seed: int,
        regime: RegimeSpec,
        era_index: int,
        episode_index: int,
        private_stores: dict[str, PersistentStore],
        shared_store: PersistentStore,
    ) -> dict[str, Observation]:
        """Reset environment state for a new episode and return initial observations."""

    @abstractmethod
    def agent_ids(self) -> list[str]:
        """Ordered list of agent IDs active in the current episode."""

    def seat_roles(self) -> dict[str, str]:
        """Role of each seat in the current episode, resolved after reset."""
        return {seat: seat for seat in self.agent_ids()}

    @abstractmethod
    def step(
        self,
        turns: dict[str, AgentTurn],
        private_stores: dict[str, PersistentStore],
        shared_store: PersistentStore,
    ) -> tuple[
        dict[str, Observation],
        dict[str, float],
        bool,
        dict[str, dict[str, Any]],
        bool,
    ]:
        """Advance all agents by one synchronized step.

        Returns:
            observations: next observation per agent
            rewards: dense or terminal verifiable reward per agent
            done: whether episode terminated
            infos: per-agent structured diagnostics
            context_reset_triggered: whether agents' ephemeral contexts must reset now
        """

    @abstractmethod
    def episode_metrics(self) -> dict[str, float]:
        """Verifiable, programmatic episode-level metrics (0.0-1.0 primary score included)."""

    @abstractmethod
    def make_scripted_partner(self, archetype: str, seed: int) -> Any:
        """Construct a deterministic scripted partner policy for cross-play evaluation."""
