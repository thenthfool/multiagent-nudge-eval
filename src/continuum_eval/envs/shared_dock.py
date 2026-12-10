"""Shared Dock adapter for the continual harness and synchronized training gym."""

from __future__ import annotations

from typing import Any

from continuum_eval.agent import Agent
from continuum_eval.env import MultiAgentEnv
from continuum_eval.storage import PersistentStore
from continuum_eval.types import AgentTurn, Observation, RegimeSpec
from flock_flow.agents import scripted_agent
from flock_flow.game import generate_scenario
from flock_flow.runner import DEFAULT_COMMIT_TOKENS, DEFAULT_MESSAGE_TOKENS, DockEpisode, Reply


ROLES_BY_AGENT = {"agent_0": "dock", "agent_1": "A", "agent_2": "B"}


class SharedDockEnv(MultiAgentEnv):
    name = "shared_dock"

    def agent_ids(self) -> list[str]:
        return list(ROLES_BY_AGENT)

    def reset(
        self,
        seed: int,
        regime: RegimeSpec,
        era_index: int,
        episode_index: int,
        private_stores: dict[str, PersistentStore],
        shared_store: PersistentStore,
    ) -> dict[str, Observation]:
        params = regime.env_params
        if params.get("num_agents", 3) != 3:
            raise ValueError("Shared Dock requires three agents")
        self.episode = DockEpisode(
            generate_scenario(seed),
            protocol=params.get("protocol", "discussion"),
            message_tokens=int(params.get("message_tokens", DEFAULT_MESSAGE_TOKENS)),
            commit_tokens=int(params.get("commit_tokens", DEFAULT_COMMIT_TOKENS)),
        )
        self.era_id = regime.era_id
        self.era_index = era_index
        self.episode_index = episode_index
        return self._observe()

    def _observe(self) -> dict[str, Observation]:
        observations = {}
        for agent_id, role in ROLES_BY_AGENT.items():
            request = self.episode.request(role) if role in self.episode.active_roles else {}
            messages = request.pop("messages", [])
            observations[agent_id] = Observation(
                agent_id=agent_id,
                env_name=self.name,
                era_id=self.era_id,
                era_index=self.era_index,
                episode_index=self.episode_index,
                step=self.episode.step,
                max_steps=len(self.episode.stages),
                shift_index=0,
                just_reset_context=False,
                public_state={"protocol": self.episode.protocol, "phase": self.episode.phase},
                private_state=request,
                available_actions=[{"type": request["phase"], "instructions": request["instructions"]}] if request else [],
                messages=messages,
            )
        return observations

    def step(
        self,
        turns: dict[str, AgentTurn],
        private_stores: dict[str, PersistentStore],
        shared_store: PersistentStore,
    ) -> tuple[dict[str, Observation], dict[str, float], bool, dict[str, dict[str, Any]], bool]:
        replies = {}
        for agent_id, role in ROLES_BY_AGENT.items():
            if role in self.episode.active_roles:
                turn = turns[agent_id]
                action = turn.message if self.episode.phase == "message" else turn.action
                replies[role] = Reply(action, turn.metadata.get("output_tokens"))
        self.episode.advance(replies)
        result = self.episode.result
        reward = result["score"] / 100 if result is not None else 0.0
        rewards = {agent_id: reward for agent_id in ROLES_BY_AGENT}
        infos = {agent_id: {"errors": list(result["errors"])} if result else {} for agent_id in ROLES_BY_AGENT}
        return self._observe(), rewards, self.episode.done, infos, False

    def episode_metrics(self) -> dict[str, float]:
        result = self.episode.result
        if result is None:
            raise RuntimeError("Shared Dock scores the episode after commitments")
        return {
            "primary_score": result["score"] / 100,
            "valid_plan": float(result["valid"]),
            "optimal_plan": float(result["optimal"]),
            "shipped_points": float(result["shipped_points"]),
            "optimal_points": float(result["optimal_points"]),
        }

    def make_scripted_partner(self, archetype: str, seed: int) -> Agent:
        return SharedDockPartner("shared_dock_cooperator")


class SharedDockPartner(Agent):
    def act(self, obs: Observation, private_store: PersistentStore, shared_store: PersistentStore) -> AgentTurn:
        if not obs.available_actions:
            return AgentTurn(action={})
        turn = {**obs.private_state, "messages": obs.messages}
        action = scripted_agent(turn).action
        if turn["phase"] == "message":
            return AgentTurn(action={}, message=action)
        return AgentTurn(action=action)
