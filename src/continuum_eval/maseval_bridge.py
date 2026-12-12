"""Run frozen Shared Dock worlds through MASEval's evaluation lifecycle."""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from dataclasses import asdict
from typing import Any

from maseval import AgentAdapter, AgentError, Benchmark, Environment, Task

from continuum_eval.agent import Agent
from continuum_eval.agents.llm_adapter import LLMAgentAdapter
from continuum_eval.envs.shared_dock import ROLES_BY_AGENT, SharedDockEnv
from continuum_eval.harness import ContinualHarness, HarnessConfig
from continuum_eval.seeds import DEFAULT_SEED_POLICY
from continuum_eval.storage import PersistentStore
from continuum_eval.types import AgentTurn, EpisodeTrajectory, Observation, RegimeSpec
from flock_flow.artifacts import VERIFIER_VERSION, fingerprint, parse_scenario, suite_scenarios


class MASEvalPolicy(LLMAgentAdapter):
    """Use a framework's MASEval adapter as one seat, opening fresh sessions at resets."""

    def __init__(self, name: str, open_session: Callable[[], AgentAdapter]) -> None:
        super().__init__(name, self._complete)
        self._open_session = open_session
        self._session: AgentAdapter | None = None

    def reset_episode(self, agent_id: str, episode_meta: dict[str, Any]) -> None:
        super().reset_episode(agent_id, episode_meta)
        self._session = None

    def on_context_reset(self, reason: str, step: int) -> None:
        super().on_context_reset(reason, step)
        self._session = None

    def clone_frozen(self) -> MASEvalPolicy:
        clone = MASEvalPolicy(self.name, self._open_session)
        clone.frozen = True
        return clone

    def act(self, obs: Observation, private_store: PersistentStore, shared_store: PersistentStore) -> AgentTurn:
        if not obs.available_actions:
            return AgentTurn(action={})
        return super().act(obs, private_store, shared_store)

    def _complete(self, messages: list[dict[str, str]], tools: list[dict[str, Any]]) -> dict[str, Any]:
        if self._session is None:
            self._session = self._open_session()
        response = self._session.run(json.dumps({"messages": messages, "tools": tools}))
        if isinstance(response, str):
            try:
                response = json.loads(response)
            except json.JSONDecodeError as error:
                raise AgentError("seat response must be a JSON object", component=self.name) from error
        if not isinstance(response, dict) or not isinstance(response.get("action"), dict):
            raise AgentError("seat response must contain an action object", component=self.name)
        return response


def seat_actions(trajectories: Mapping[str, EpisodeTrajectory]) -> dict[str, list[dict[str, Any]]]:
    """Keep submitted actions and messages without prompts, backend logs, or memory contents."""
    return {
        ROLES_BY_AGENT[agent_id]: [
            {
                "step": transition.observation.step,
                "phase": transition.observation.public_state["phase"],
                "action": transition.turn.action,
                "message": transition.turn.message,
                "output_tokens": transition.turn.metadata.get("output_tokens"),
            }
            for transition in trajectory.transitions if transition.observation.available_actions
        ]
        for agent_id, trajectory in trajectories.items()
    }


class _DockEnvironment(Environment):
    def setup_state(self, environment_data):
        self.roster: dict[str, Agent] = {}
        self.agent_seeds: dict[str, int | None] = {}
        self.actions: dict[str, list[dict[str, Any]]] = {}
        return parse_scenario(json.loads(environment_data["world"]))

    def create_tools(self):
        return {}

    def gather_traces(self):
        return {**super().gather_traces(), "seat_actions": self.actions}

    def gather_config(self):
        return {
            **super().gather_config(),
            "world_seed": self.state.seed,
            "roster": {
                ROLES_BY_AGENT[seat]: {"policy": agent.name, "sampling_seed": self.agent_seeds[seat]}
                for seat, agent in self.roster.items()
            },
        }


class SharedDockBenchmark(Benchmark):
    """Evaluate one resolved role roster on a versioned suite using the native driver."""

    def __init__(
        self,
        regime: RegimeSpec,
        roster: Mapping[str, Callable[[int | None], Agent]],
        *,
        config: HarnessConfig | None = None,
        seed_band: str | None = None,
        **benchmark_options: Any,
    ) -> None:
        if regime.env_name != "shared_dock":
            raise ValueError("SharedDockBenchmark requires a shared_dock regime")
        if set(roster) != set(ROLES_BY_AGENT.values()):
            raise ValueError("Shared Dock requires factories for roles dock, A, and B")
        self.regime = regime
        self.roster = dict(roster)
        self.harness = ContinualHarness(config)
        if self.harness.config.seed_policy is not None and seed_band is None:
            raise ValueError("a Shared Dock seed policy requires a named seed_band")
        self.seed_band = seed_band
        self.seed_policy = self.harness.config.seed_policy or DEFAULT_SEED_POLICY
        if self.seed_band is not None:
            self.seed_policy.band(self.seed_band)
        super().__init__(**benchmark_options)

    def run_suite(self, suite: dict[str, Any]) -> list[dict[str, Any]]:
        suite_scenarios(suite)
        tasks = [
            Task(
                id=f"shared-dock:{world['seed']}:{fingerprint(world)}",
                query="",
                environment_data={"world": json.dumps(world)},
            ).freeze()
            for world in suite["scenarios"]
        ]
        return self.run(tasks, agent_data={})

    def setup_environment(self, agent_data, task, seed_generator):
        environment = _DockEnvironment(task.environment_data)
        if self.seed_band is not None:
            self.seed_policy.assert_in_band(self.seed_band, environment.state.seed)
        return environment

    def setup_agents(self, agent_data, environment, task, user, seed_generator):
        for seat, role in ROLES_BY_AGENT.items():
            seed = seed_generator.derive_seed(f"seats/{role}")
            environment.agent_seeds[seat] = seed
            environment.roster[seat] = self.roster[role](seed)
        if len({id(agent) for agent in environment.roster.values()}) != len(ROLES_BY_AGENT):
            raise ValueError("each role factory must return an independent agent instance")
        # The native driver invokes seats. Only the redacted environment trace is registered.
        return [], {}

    def setup_evaluators(self, environment, task, agents, user, seed_generator):
        return []

    def get_model_adapter(self, model_id, **kwargs):
        raise NotImplementedError("provide models through the role factories")

    def run_agents(self, agents, task, environment, query):
        config = self.harness.config
        private = {seat: PersistentStore(seat, config.private_budget) for seat in ROLES_BY_AGENT}
        shared = PersistentStore("shared", config.shared_budget)
        trajectories, metrics = self.harness.run_episode(
            self.regime, 0, 0, environment.state.seed, "eval_ood", environment.roster, private, shared,
            learn=False, environment=SharedDockEnv(environment.state),
        )
        environment.actions = seat_actions(trajectories)
        return metrics

    def evaluate(self, evaluators, agents, final_answer, traces):
        config = self.harness.config
        return [{
            "metrics": final_answer,
            "verifier_version": VERIFIER_VERSION,
            "regime": asdict(self.regime),
            "private_budget": asdict(config.private_budget),
            "shared_budget": asdict(config.shared_budget),
            "seed_band": self.seed_band,
            "seed_policy_sha256": self.seed_policy.fingerprint() if self.seed_band is not None else None,
        }]
