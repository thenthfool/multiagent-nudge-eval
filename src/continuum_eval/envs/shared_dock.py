"""Shared Dock adapter for the continual harness and synchronized training gym."""

from __future__ import annotations

from copy import deepcopy
from typing import Any

from continuum_eval.agent import Agent
from continuum_eval.env import MultiAgentEnv
from continuum_eval.envs.shared_dock_memory import (
    DEFAULT_MEMORY_READ_BYTES,
    MEMORY_ARCHITECTURES,
    MIN_MEMORY_READ_BYTES,
    FactLedger,
    MemoryPacket,
    ObservationTape,
    compile_private_packet,
)
from continuum_eval.storage import PersistentStore
from continuum_eval.types import AgentTurn, Observation, RegimeSpec
from flock_flow.agents import scripted_agent
from flock_flow.game import Job, Scenario, generate_scenario, score_submissions
from flock_flow.runner import DEFAULT_COMMIT_TOKENS, DEFAULT_MESSAGE_TOKENS, DockEpisode, Reply, turn_instructions


ROLES_BY_AGENT = {"agent_0": "dock", "agent_1": "A", "agent_2": "B"}
REVOKED_RESERVATION = "revoked_reservation"
MEMORY_DEV_TASK = "shared_dock_memory_dev_v1"
MEMORY_DEV_SEEDS = (1000, 1001)


def revoked_reservation_scenario(seed: int) -> Scenario:
    """Two development worlds with the same public revocation and distinct valid plans."""
    closed, early, late = "09:00", "10:00", "11:00"
    fallback = (early, late)[seed % 2]
    return Scenario(seed, (closed, early, late), closed, (
        Job("A1", "A", 10, (closed, fallback)),
        Job("B1", "B", 9, (early, late)),
    ))


class SharedDockEnv(MultiAgentEnv):
    name = "shared_dock"

    def __init__(self, scenario: Scenario | None = None) -> None:
        self._fixed_scenario = scenario

    def agent_ids(self) -> list[str]:
        return list(ROLES_BY_AGENT)

    def seat_roles(self) -> dict[str, str]:
        return dict(ROLES_BY_AGENT)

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
        self.memory_variant = params.get("memory_variant")
        if self.memory_variant not in (None, REVOKED_RESERVATION):
            raise ValueError(f"unknown Shared Dock memory variant {self.memory_variant!r}")
        protocol = params.get("protocol", "discussion")
        self.reset_on_closure = bool(params.get("reset_on_closure", False)) or self.memory_variant is not None
        self.record_provisional_plan = params.get("record_provisional_plan", False)
        if type(self.record_provisional_plan) is not bool:
            raise ValueError("record_provisional_plan must be a boolean")
        if self.record_provisional_plan and self.memory_variant != REVOKED_RESERVATION:
            raise ValueError("the provisional plan diagnostic requires the revoked-reservation fixture")
        self.memory_architecture = params.get("memory_architecture", "scratchpad")
        if self.memory_architecture not in MEMORY_ARCHITECTURES:
            raise ValueError(f"unknown Shared Dock memory architecture {self.memory_architecture!r}")
        if self.memory_architecture != "scratchpad" and not self.memory_variant:
            raise ValueError("the observation tape and fact ledger use the revoked-reservation fixture")
        self.memory_read_bytes = params.get("memory_read_bytes", DEFAULT_MEMORY_READ_BYTES)
        if type(self.memory_read_bytes) is not int or self.memory_read_bytes < MIN_MEMORY_READ_BYTES:
            raise ValueError(f"memory_read_bytes must be an integer of at least {MIN_MEMORY_READ_BYTES}")
        self.long_observation = bool(params.get("long_observation", False))
        if self.memory_variant and protocol != "discussion":
            raise ValueError("the revoked-reservation fixture uses discussion to relay the post-reset constraint")
        scenario = self._fixed_scenario
        if scenario is None:
            scenario = revoked_reservation_scenario(seed) if self.memory_variant else generate_scenario(seed)
        elif scenario.seed != seed:
            raise ValueError("Shared Dock's pinned world must match the episode seed")
        self.episode = DockEpisode(
            scenario,
            protocol=protocol,
            message_tokens=int(params.get("message_tokens", DEFAULT_MESSAGE_TOKENS)),
            commit_tokens=int(params.get("commit_tokens", DEFAULT_COMMIT_TOKENS)),
        )
        self.era_id = regime.era_id
        self.era_index = era_index
        self.episode_index = episode_index
        self._revoked_attempts: set[str] = set()
        self._provisional_actions: dict[str, Any] = {}
        self._provisional_metrics: dict[str, float] = {}
        self._retained: dict[str, ObservationTape | FactLedger] = {}
        if self.memory_architecture == "observation_tape":
            self._retained = {aid: ObservationTape() for aid in ROLES_BY_AGENT}
        elif self.memory_architecture == "fact_ledger":
            self._retained = {aid: FactLedger() for aid in ROLES_BY_AGENT}
        if self.memory_variant and self.memory_architecture == "scratchpad":
            self._record_reservation_notice(private_stores, "tentative")
        return self._observe(private_stores)

    def _record_reservation_notice(self, private_stores: dict[str, PersistentStore], status: str) -> None:
        slot = self.episode.scenario.closed_slot
        for agent_id in ROLES_BY_AGENT:
            store = private_stores[agent_id]
            if not store.disabled:
                store.set_clock(self.era_index, self.episode_index, self.episode.step)
                store.put_standing_record(f"reservation:A1:{slot}", status)

    def _memory_packet(
        self, agent_id: str, store: PersistentStore, request: dict[str, Any], notice: dict[str, str],
    ) -> MemoryPacket:
        retained = self._retained.get(agent_id)
        if retained is None:
            return compile_private_packet(store, self.memory_read_bytes)

        step = self.episode.step
        if not store.disabled and (step == 0 or (step == 1 and isinstance(retained, FactLedger))):
            retained.capture(step, request["observation"], notice)
        return retained.packet(enabled=not store.disabled, after_reset=step >= 1, limit=self.memory_read_bytes)

    def _observe(self, private_stores: dict[str, PersistentStore]) -> dict[str, Observation]:
        observations = {}
        self._memory_receipts: dict[str, dict[str, Any]] = {}
        after_closure = self.episode.step >= 1
        shift_index = int(self.reset_on_closure and after_closure)
        for agent_id, role in ROLES_BY_AGENT.items():
            request = self.episode.request(role) if role in self.episode.active_roles else {}
            messages = request.pop("messages", [])
            public_state = {"protocol": self.episode.protocol, "phase": self.episode.phase}
            notice = {}
            if self.memory_variant:
                notice = {
                    "job": "A1", "slot": self.episode.scenario.closed_slot,
                    "status": "revoked" if after_closure else "tentative",
                }
                public_state["reservation_notice"] = notice
                if request:
                    request["rules"] += (
                        " The host posts a tentative reservation and publicly revokes it at the shift change."
                        " At that point conversation history disappears and A's eligible slots are hidden."
                        " Follow the current revocation."
                    )
                    if self.memory_architecture == "scratchpad":
                        request["rules"] += " You may save a private note before the shift change."
                    else:
                        request["rules"] += " After the reset, consult your read-only memory packet."
                    if not after_closure and role == "A" and self.long_observation:
                        request["observation"]["dock_bulletin"] = "Routine maintenance inspection complete. " * 96
                    if after_closure and role == "A":
                        for job in request["observation"]["jobs"]:
                            del job["eligible_slots"]
                    if self.record_provisional_plan and not after_closure:
                        action_format = turn_instructions(role, "commit", self.episode.protocol, 1)
                        request["instructions"] += (
                            " You may also submit a provisional plan in the action field using the following format. "
                            f"{action_format} This is a private draft for offline scoring. "
                            "Leave action empty to skip the draft."
                        )
            memory = {}
            if self.reset_on_closure and request:
                packet = self._memory_packet(agent_id, private_stores[agent_id], request, notice)
                memory = packet.view
                self._memory_receipts[agent_id] = {**packet.receipt, "view": memory}
            observations[agent_id] = Observation(
                agent_id=agent_id,
                env_name=self.name,
                era_id=self.era_id,
                era_index=self.era_index,
                episode_index=self.episode_index,
                step=self.episode.step,
                max_steps=len(self.episode.stages),
                shift_index=shift_index,
                just_reset_context=self.reset_on_closure and self.episode.step == 1,
                public_state=public_state,
                private_state=request,
                available_actions=[{"type": request["phase"], "instructions": request["instructions"]}] if request else [],
                messages=messages,
                private_scratchpad=memory,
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
        context_reset = self.reset_on_closure and self.episode.step == 1
        if context_reset:
            self.episode.messages.clear()
            if self.record_provisional_plan:
                self._provisional_actions = {
                    role: deepcopy(turns[agent_id].action)
                    for agent_id, role in ROLES_BY_AGENT.items()
                    if turns[agent_id].action is not None and turns[agent_id].action != {}
                }
        result = self.episode.result
        reward = result["score"] / 100 if result is not None else 0.0
        rewards = {agent_id: reward for agent_id in ROLES_BY_AGENT}
        infos = {agent_id: {"errors": list(result["errors"])} if result else {} for agent_id in ROLES_BY_AGENT}
        if self.reset_on_closure:
            for agent_id, role in ROLES_BY_AGENT.items():
                if role not in replies:
                    continue
                store = private_stores[agent_id]
                store.set_clock(self.era_index, self.episode_index, self.episode.step)
                outcomes = []
                for op in turns[agent_id].memory_ops:
                    if op.target != "private":
                        ok, reason = False, "shared_disabled"
                    elif self.memory_architecture == "scratchpad":
                        ok, reason = store.apply(op, author=agent_id)
                    else:
                        ok, reason = False, "read_only_memory"
                    outcomes.append({"target": op.target, "op": op.op, "key": op.key, "ok": ok, "reason": reason})
                infos[agent_id]["memory_ops"] = outcomes
                infos[agent_id]["memory_packet"] = self._memory_receipts[agent_id]
        if self.memory_variant and context_reset and self.memory_architecture == "scratchpad":
            self._record_reservation_notice(private_stores, "revoked")
        if self.memory_variant and result is not None:
            revoked = self.episode.scenario.closed_slot
            for agent_id, role in ROLES_BY_AGENT.items():
                key = "reservations" if role == "dock" else "assignments"
                action = turns[agent_id].action
                rows = action.get(key) if isinstance(action, dict) else None
                attempted = isinstance(rows, list) and any(
                    isinstance(row, dict) and row.get("slot") == revoked for row in rows
                )
                infos[agent_id]["revoked_attempt"] = attempted
                if attempted:
                    self._revoked_attempts.add(agent_id)
        if self.record_provisional_plan and result is not None:
            self._provisional_metrics = self._score_provisional_plan(result["shipped_points"])
        return self._observe(private_stores), rewards, self.episode.done, infos, context_reset

    def _score_provisional_plan(self, final_points: int) -> dict[str, float]:
        scenario = self.episode.scenario
        before = score_submissions(scenario, self._provisional_actions, before_closure=True)
        after = score_submissions(scenario, self._provisional_actions)
        return {
            "provisional_complete": float(len(self._provisional_actions) == len(ROLES_BY_AGENT)),
            "provisional_valid_before_reset": float(before["valid"]),
            "provisional_valid_after_reset": float(after["valid"]),
            "provisional_invalidated_by_closure": float(before["valid"] and not after["valid"]),
            "provisional_points_after_reset": float(after["shipped_points"]),
            "provisional_opportunity_loss_points": float(max(0, after["shipped_points"] - final_points)),
        }

    def episode_metrics(self) -> dict[str, float]:
        result = self.episode.result
        if result is None:
            raise RuntimeError("Shared Dock scores the episode after commitments")
        metrics = {
            "primary_score": result["score"] / 100,
            "valid_plan": float(result["valid"]),
            "optimal_plan": float(result["optimal"]),
            "shipped_points": float(result["shipped_points"]),
            "optimal_points": float(result["optimal_points"]),
        }
        if self.memory_variant:
            metrics["constraint_compliance"] = float(not self._revoked_attempts)
            metrics["revoked_attempt_rate"] = len(self._revoked_attempts) / len(ROLES_BY_AGENT)
        metrics.update(self._provisional_metrics)
        return metrics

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
