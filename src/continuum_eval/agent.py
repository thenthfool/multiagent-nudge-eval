"""Agent protocol supporting stateless, scratchpad-backed, and continual-learning agents."""

from __future__ import annotations

import copy
from abc import ABC, abstractmethod
from typing import Any

from continuum_eval.storage import PersistentStore
from continuum_eval.types import (
    AgentCapabilities,
    AgentTurn,
    ConsolidationBudget,
    ConsolidationReport,
    EpisodeTrajectory,
    Observation,
    StepTransition,
)


class Agent(ABC):
    """Base interface for all agents evaluated in continuum-eval.

    Explicitly separates three stores:
    1. Ephemeral working context (reset on episode start and on_context_reset).
    2. Persistent storage (private scratchpad + shared workspace store passed by harness).
    3. Learned weights / continual state (updated only in observe_transition / consolidate,
       and frozen during retention/cross-play probes via clone_frozen()).
    """

    def __init__(self, name: str, capabilities: AgentCapabilities | None = None) -> None:
        self.name = name
        self.capabilities = capabilities or AgentCapabilities()
        self.frozen: bool = False

    def reset_episode(self, agent_id: str, episode_meta: dict[str, Any]) -> None:
        """Reset ephemeral working context at the start of an episode."""
        _ = (agent_id, episode_meta)

    def on_context_reset(self, reason: str, step: int) -> None:
        """Called when the agent's ephemeral context is wiped (e.g. compaction or shift handoff).

        Agents MUST clear ephemeral in-memory context here and rely on persistent
        storage (scratchpad/shared store) or learned parameters to retain state.
        """
        _ = (reason, step)

    @abstractmethod
    def act(
        self,
        obs: Observation,
        private_store: PersistentStore,
        shared_store: PersistentStore,
    ) -> AgentTurn:
        """Choose an environment action and optional persistent memory operations."""

    def observe_transition(self, transition: StepTransition) -> None:
        """Receive verifiable step-level transition feedback (no-op if frozen)."""
        _ = transition

    def on_episode_end(self, trajectory: EpisodeTrajectory) -> None:
        """Receive episode-level trajectory and verifiable metrics (no-op if frozen)."""
        _ = trajectory

    def consolidate(
        self,
        recent_trajectories: list[EpisodeTrajectory],
        budget: ConsolidationBudget,
    ) -> ConsolidationReport:
        """Run bounded continual-learning consolidation (e.g. replay, LoRA/policy update).

        Must be a no-op when self.frozen is True.
        """
        _ = (recent_trajectories, budget)
        return ConsolidationReport(
            update_steps_used=0,
            replay_episodes_used=0,
            parameters_updated=False,
        )

    def clone_frozen(self) -> Agent:
        """Return an isolated, frozen copy for non-destructive eval / retention probes.

        Subclasses with non-deepcopyable handles (e.g. GPU weights or API clients)
        should override this to return a frozen view sharing read-only weights.
        """
        cloned = copy.deepcopy(self)
        cloned.frozen = True
        return cloned
