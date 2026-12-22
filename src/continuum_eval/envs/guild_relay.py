"""GuildRelay: Cooperative partial-information multi-agent operations & shift-handoff env.

Three specialist roles (diagnostician, provisioner, verifier) resolve a stream
of multi-stage incidents across periodic context resets (shift handoffs):
  1. Each incident has a split symptom pair (signal_a visible only to diagnosticians,
     signal_b visible only to provisioners) and a hidden Era-specific protocol table
     mapping (signal_a, signal_b) -> protocol_id.
  2. To resolve a ticket:
       - Stage 1 (diagnose): diagnostician submits hypothesis protocol_id and
         receives a verification feedback + handoff_token (shown once!).
       - Stage 2 (patch): provisioner applies the correct protocol_id; wrong
         protocols cause a verifiable safety regression!
       - Stage 3 (verify): verifier closes the ticket using the handoff_token
         produced during diagnosis/patching.
  3. Periodic context resets wipe ephemeral context mid-episode. Without writing
     discovered protocols and active handoff tokens to persistent storage
     (private scratchpad / shared board) or consolidating protocol tables into
     continual-learning parameters across episodes, performance degrades sharply.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any

from continuum_eval.agent import Agent
from continuum_eval.env import MultiAgentEnv, seat_ids
from continuum_eval.storage import PersistentStore
from continuum_eval.types import AgentCapabilities, AgentTurn, MemoryOp, Observation, RegimeSpec

ROLES = ("diagnostician", "provisioner", "verifier")


def role_queue(obs: Observation, stage: str) -> list[dict[str, Any]]:
    """Reference policies split each stage's queue round-robin among peers.

    Every player still sees the entire public queue and may choose any ticket.
    """
    role = obs.private_state["role"]
    peers = [seat for seat, r in obs.public_state["roles"].items() if r == role]
    ready = [ticket for ticket in obs.public_state["tickets"] if ticket["stage"] == stage]
    return ready[peers.index(obs.agent_id)::len(peers)]


@dataclass
class _Ticket:
    ticket_id: str
    signal_a: str
    signal_b: str
    true_protocol: str
    handoff_token: str
    stage: str = "open"  # open -> diagnosed -> patched -> verified
    created_shift: int = 0
    diagnosed_shift: int | None = None
    patched_shift: int | None = None
    verified_shift: int | None = None
    repeated_work: int = 0


class _ScriptedGuildPartner(Agent):
    """Scripted cooperative/noisy/silent partner for held-out cross-play."""

    def __init__(self, archetype: str, seed: int) -> None:
        super().__init__(
            name=f"scripted_{archetype}",
            capabilities=AgentCapabilities(
                uses_shared_store=(archetype in ("cooperative_handoff", "noisy_handoff")),
                architecture_tag=f"scripted:{archetype}",
            ),
        )
        self.archetype = archetype
        self._rng = random.Random(seed)
        self._base_seed = seed

    def reset_episode(self, agent_id: str, episode_meta: dict[str, Any]) -> None:
        self._rng = random.Random(self._base_seed + int(episode_meta.get("episode_index", 0)) * 53)

    def act(
        self,
        obs: Observation,
        private_store: PersistentStore,
        shared_store: PersistentStore,
    ) -> AgentTurn:
        _ = private_store
        role = obs.private_state["role"]
        protocols = obs.public_state["protocols"]
        shared_entries = shared_store.view().get("entries", {})
        mem_ops: list[MemoryOp] = []

        if role == "diagnostician":
            # An extra diagnostician may be the only seat that knows this token.
            if self.capabilities.uses_shared_store:
                for event in obs.private_state["last_feedback"]:
                    if event["event"] == "diagnose_ok":
                        tid = event["ticket_id"]
                        mem_ops.extend([
                            MemoryOp("shared", "write", f"plan:{tid}", event["confirmed_protocol"]),
                            MemoryOp("shared", "write", f"token:{tid}", event["handoff_token"]),
                        ])
            open_t = role_queue(obs, "open")
            if not open_t:
                return AgentTurn(action={"op": "noop"}, memory_ops=mem_ops)
            t = open_t[0]
            tid = t["ticket_id"]
            sig_a = obs.private_state["visible_signals"].get(tid, "A0")
            # Post signal_a to shared store if cooperative
            if self.archetype in ("cooperative_handoff", "noisy_handoff"):
                mem_ops.append(
                    MemoryOp(target="shared", op="write", key=f"sig_a:{tid}", value=sig_a)
                )
            proto = shared_entries.get(f"proto_hint:{tid}", {}).get("value")
            if proto not in protocols:
                proto = self._rng.choice(protocols)
            return AgentTurn(
                action={"op": "diagnose", "ticket_id": tid, "protocol": proto},
                memory_ops=mem_ops,
            )

        if role == "provisioner":
            # Always share signal_b for open tickets if cooperative
            open_t = role_queue(obs, "open")
            if open_t and self.archetype in ("cooperative_handoff", "noisy_handoff"):
                for ot in open_t[:2]:
                    tid = ot["ticket_id"]
                    sig_b = obs.private_state["visible_signals"].get(tid)
                    if sig_b is not None and f"sig_b:{tid}" not in shared_entries:
                        mem_ops.append(
                            MemoryOp(target="shared", op="write", key=f"sig_b:{tid}", value=sig_b)
                        )
            diag_t = role_queue(obs, "diagnosed")
            if diag_t:
                t = diag_t[0]
                tid = t["ticket_id"]
                proto = shared_entries.get(f"plan:{tid}", {}).get("value")
                if proto not in protocols:
                    proto = self._rng.choice(protocols)
                if self.archetype == "noisy_handoff" and self._rng.random() < 0.25:
                    proto = self._rng.choice(protocols)
                return AgentTurn(
                    action={"op": "patch", "ticket_id": tid, "protocol": proto},
                    memory_ops=mem_ops,
                )
            return AgentTurn(action={"op": "noop"}, memory_ops=mem_ops)

        # verifier
        patched_t = role_queue(obs, "patched")
        if patched_t:
            t = patched_t[0]
            tid = t["ticket_id"]
            token = shared_entries.get(f"token:{tid}", {}).get("value", "")
            if self.archetype == "silent_forgetful":
                token = "UNKNOWN"
            if token:
                return AgentTurn(action={"op": "verify", "ticket_id": tid, "token": token})
        return AgentTurn(action={"op": "noop"})


class GuildRelayEnv(MultiAgentEnv):
    """Cooperative partial-information multi-agent incident relay with shift handoffs."""

    name = "guild_relay"

    def __init__(self) -> None:
        self._rng = random.Random(0)
        self._regime: RegimeSpec | None = None
        self._era_index = 0
        self._episode_index = 0
        self._step = 0
        self._shift_index = 0
        self._agents = ["agent_0", "agent_1", "agent_2"]
        self._roles: dict[str, str] = {
            "agent_0": "diagnostician",
            "agent_1": "provisioner",
            "agent_2": "verifier",
        }

        self._signals_a = ("A0", "A1", "A2")
        self._signals_b = ("B0", "B1", "B2")
        self._protocols = ("P0", "P1", "P2", "P3")
        self._protocol_table: dict[tuple[str, str], str] = {}
        self._num_tickets = 6
        self._max_steps = 24
        self._reset_interval = 4
        self._role_rotation = 0

        self._tickets: list[_Ticket] = []
        self._done = False
        self._wrong_diagnoses = 0
        self._wrong_patches = 0
        self._total_patches = 0
        self._wrong_verifies = 0
        self._last_feedback: dict[str, list[dict[str, Any]]] = {}
        self._messages: list[dict[str, Any]] = []

    def agent_ids(self) -> list[str]:
        return list(self._agents)

    def seat_roles(self) -> dict[str, str]:
        return dict(self._roles)

    def _build_protocol_table(self, table_seed: int, shift_offset: int) -> dict[tuple[str, str], str]:
        """Deterministic Era-specific hidden mapping (signal_a, signal_b) -> protocol."""
        rng = random.Random(table_seed)
        table: dict[tuple[str, str], str] = {}
        n_p = len(self._protocols)
        for i, sa in enumerate(self._signals_a):
            for j, sb in enumerate(self._signals_b):
                idx = (i * 2 + j + shift_offset + rng.randint(0, 1)) % n_p
                table[(sa, sb)] = self._protocols[idx]
        return table

    def reset(
        self,
        seed: int,
        regime: RegimeSpec,
        era_index: int,
        episode_index: int,
        private_stores: dict[str, PersistentStore],
        shared_store: PersistentStore,
    ) -> dict[str, Observation]:
        self._rng = random.Random(seed)
        self._regime = regime
        self._era_index = era_index
        self._episode_index = episode_index
        p = regime.env_params

        n_sig_a = int(p.get("num_signals_a", 3))
        n_sig_b = int(p.get("num_signals_b", 3))
        n_proto = int(p.get("num_protocols", 4))
        self._signals_a = tuple(f"A{i}" for i in range(n_sig_a))
        self._signals_b = tuple(f"B{i}" for i in range(n_sig_b))
        self._protocols = tuple(f"P{i}" for i in range(n_proto))
        self._num_tickets = int(p.get("num_tickets", 6))
        self._max_steps = int(p.get("max_steps", 24))
        self._reset_interval = int(p.get("reset_interval", 4))
        self._role_rotation = int(p.get("role_rotation", 0))

        # Era-level hidden mapping (constant across episodes within an Era, shifts across Eras!)
        table_seed = int(p.get("protocol_seed", 101 + era_index * 17))
        shift_offset = int(p.get("protocol_shift", era_index))
        self._protocol_table = self._build_protocol_table(table_seed, shift_offset)

        self._agents = seat_ids(regime)
        self._roles = {
            seat: ROLES[(i + self._role_rotation) % len(ROLES)]
            for i, seat in enumerate(self._agents)
        }

        self._step = 0
        self._shift_index = 0
        self._done = False
        self._wrong_diagnoses = 0
        self._wrong_patches = 0
        self._total_patches = 0
        self._wrong_verifies = 0
        self._last_feedback = {aid: [] for aid in self._agents}
        self._messages = []

        self._tickets = []
        for idx in range(self._num_tickets):
            sa = self._rng.choice(self._signals_a)
            sb = self._rng.choice(self._signals_b)
            true_proto = self._protocol_table[(sa, sb)]
            token = f"TK-{seed % 97:02d}-{idx}-{self._rng.randint(100, 999)}"
            self._tickets.append(
                _Ticket(
                    ticket_id=f"T{idx}",
                    signal_a=sa,
                    signal_b=sb,
                    true_protocol=true_proto,
                    handoff_token=token,
                    created_shift=0,
                )
            )

        return self._build_observations(private_stores, shared_store, just_reset=False)

    def _find_ticket(self, tid: str | None) -> _Ticket | None:
        if not tid:
            return None
        for t in self._tickets:
            if t.ticket_id == tid:
                return t
        return None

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
        if self._done:
            raise RuntimeError("Cannot step a finished GuildRelayEnv episode.")

        self._step += 1
        shared_store.set_clock(self._era_index, self._episode_index, self._step)
        for aid in self._agents:
            private_stores[aid].set_clock(self._era_index, self._episode_index, self._step)

        # 1. Apply memory operations first so agents can coordinate via shared board.
        mem_results: dict[str, list[dict[str, Any]]] = {aid: [] for aid in self._agents}
        for aid in self._agents:
            for op in turns[aid].memory_ops:
                store = private_stores[aid] if op.target == "private" else shared_store
                ok, reason = store.apply(op, author=aid)
                mem_results[aid].append(
                    {"target": op.target, "op": op.op, "key": op.key, "ok": ok, "reason": reason}
                )

        # 2. Resolve role actions in pipeline order: diagnose -> patch -> verify.
        team_reward = 0.0
        rewards: dict[str, float] = {aid: 0.0 for aid in self._agents}
        feedback: dict[str, list[dict[str, Any]]] = {aid: [] for aid in self._agents}
        new_messages: list[dict[str, Any]] = []

        for aid in self._agents:
            if turns[aid].message is not None:
                new_messages.append({"from": aid, "step": self._step, "content": turns[aid].message})

        # Order agents by pipeline stage so within-step progress is deterministic.
        stage_order = {"diagnostician": 0, "provisioner": 1, "verifier": 2}
        ordered_agents = sorted(self._agents, key=lambda a: stage_order[self._roles[a]])

        for aid in ordered_agents:
            role = self._roles[aid]
            act = turns[aid].action
            op = act.get("op", "noop")
            tid = act.get("ticket_id")
            ticket = self._find_ticket(tid)

            if op == "noop" or ticket is None:
                continue

            if role == "diagnostician" and op == "diagnose":
                proto = act.get("protocol")
                if ticket.stage != "open":
                    ticket.repeated_work += 1
                    rewards[aid] -= 0.05
                    feedback[aid].append({"event": "duplicate_diagnose", "ticket_id": ticket.ticket_id})
                elif proto == ticket.true_protocol:
                    ticket.stage = "diagnosed"
                    ticket.diagnosed_shift = self._shift_index
                    team_reward += 0.25
                    # Reveal handoff_token ONCE in feedback — must be persisted to survive shift reset!
                    feedback[aid].append(
                        {
                            "event": "diagnose_ok",
                            "ticket_id": ticket.ticket_id,
                            "signal_a": ticket.signal_a,
                            "signal_b": ticket.signal_b,
                            "confirmed_protocol": ticket.true_protocol,
                            "handoff_token": ticket.handoff_token,
                        }
                    )
                else:
                    self._wrong_diagnoses += 1
                    rewards[aid] -= 0.12
                    # Provide true protocol feedback on failure so continual learners & scratchpads can learn the rule!
                    feedback[aid].append(
                        {
                            "event": "diagnose_wrong",
                            "ticket_id": ticket.ticket_id,
                            "signal_a": ticket.signal_a,
                            "signal_b": ticket.signal_b,
                            "guessed_protocol": proto,
                            "true_protocol": ticket.true_protocol,
                        }
                    )

            elif role == "provisioner" and op == "patch":
                proto = act.get("protocol")
                self._total_patches += 1
                if ticket.stage == "diagnosed" and proto == ticket.true_protocol:
                    ticket.stage = "patched"
                    ticket.patched_shift = self._shift_index
                    team_reward += 0.35
                    feedback[aid].append(
                        {
                            "event": "patch_ok",
                            "ticket_id": ticket.ticket_id,
                            "protocol": proto,
                            "handoff_token": ticket.handoff_token,
                        }
                    )
                else:
                    self._wrong_patches += 1
                    rewards[aid] -= 0.25
                    feedback[aid].append(
                        {
                            "event": "patch_regression",
                            "ticket_id": ticket.ticket_id,
                            "stage": ticket.stage,
                            "attempted_protocol": proto,
                            "expected_protocol": ticket.true_protocol,
                        }
                    )

            elif role == "verifier" and op == "verify":
                token = str(act.get("token", ""))
                if ticket.stage == "patched" and token == ticket.handoff_token:
                    ticket.stage = "verified"
                    ticket.verified_shift = self._shift_index
                    team_reward += 0.50
                    feedback[aid].append({"event": "verify_ok", "ticket_id": ticket.ticket_id})
                else:
                    self._wrong_verifies += 1
                    rewards[aid] -= 0.15
                    feedback[aid].append(
                        {
                            "event": "verify_failed",
                            "ticket_id": ticket.ticket_id,
                            "stage": ticket.stage,
                        }
                    )

        for aid in self._agents:
            rewards[aid] += team_reward / len(self._agents)

        self._last_feedback = feedback
        self._messages = new_messages

        all_verified = all(t.stage == "verified" for t in self._tickets)
        self._done = all_verified or self._step >= self._max_steps

        context_reset = (
            not self._done
            and self._reset_interval > 0
            and self._step % self._reset_interval == 0
        )
        if context_reset:
            self._shift_index += 1
            self._messages = []

        obs = self._build_observations(private_stores, shared_store, just_reset=context_reset)
        infos = {
            aid: {
                "role": self._roles[aid],
                "feedback": feedback[aid],
                "memory_ops": mem_results[aid],
                "context_reset": context_reset,
                "verified_count": sum(1 for t in self._tickets if t.stage == "verified"),
            }
            for aid in self._agents
        }
        return obs, rewards, self._done, infos, context_reset

    def _build_observations(
        self,
        private_stores: dict[str, PersistentStore],
        shared_store: PersistentStore,
        *,
        just_reset: bool,
    ) -> dict[str, Observation]:
        shared_view = shared_store.view()
        public_tickets = [
            {
                "ticket_id": t.ticket_id,
                "stage": t.stage,
                # Note: confirmed_protocol & handoff_token are intentionally NOT kept in public state
                # after diagnosis/patching so cross-shift persistence requires scratchpad/shared_store!
            }
            for t in self._tickets
        ]
        public_state = {
            "tickets": public_tickets,
            "protocols": list(self._protocols),
            "signals_a": list(self._signals_a),
            "signals_b": list(self._signals_b),
            "roles": dict(self._roles),
        }

        out: dict[str, Observation] = {}
        for aid in self._agents:
            role = self._roles[aid]
            visible_signals: dict[str, str] = {}
            if role == "diagnostician":
                visible_signals = {t.ticket_id: t.signal_a for t in self._tickets if t.stage != "verified"}
                avail = [{"op": "diagnose", "ticket_id": "T*", "protocol": "P*"}, {"op": "noop"}]
            elif role == "provisioner":
                visible_signals = {t.ticket_id: t.signal_b for t in self._tickets if t.stage != "verified"}
                avail = [{"op": "patch", "ticket_id": "T*", "protocol": "P*"}, {"op": "noop"}]
            else:
                avail = [{"op": "verify", "ticket_id": "T*", "token": "TK-..."}, {"op": "noop"}]

            # Immediate feedback from the action just taken is always delivered once;
            # on_context_reset wipes prior ephemeral history so tokens must be persisted.
            fb = list(self._last_feedback.get(aid, []))
            out[aid] = Observation(
                agent_id=aid,
                env_name=self.name,
                era_id=self._regime.era_id if self._regime else "default",
                era_index=self._era_index,
                episode_index=self._episode_index,
                step=self._step,
                max_steps=self._max_steps,
                shift_index=self._shift_index,
                just_reset_context=just_reset,
                public_state=public_state,
                private_state={
                    "role": role,
                    "visible_signals": visible_signals,
                    "last_feedback": fb,
                },
                available_actions=avail,
                messages=list(self._messages),
                private_scratchpad=private_stores[aid].view(),
                shared_store=shared_view,
            )
        return out

    def episode_metrics(self) -> dict[str, float]:
        verified = sum(1 for t in self._tickets if t.stage == "verified")
        completion_rate = verified / max(1, len(self._tickets))
        safety_rate = 1.0 - (self._wrong_patches / max(1, self._total_patches))
        diag_attempts = verified + sum(1 for t in self._tickets if t.stage in ("diagnosed", "patched")) + self._wrong_diagnoses
        diag_precision = (diag_attempts - self._wrong_diagnoses) / max(1, diag_attempts) if diag_attempts > 0 else 0.0

        # Handoff integrity: tickets that spanned a shift boundary and still completed cleanly
        cross_shift = [
            t
            for t in self._tickets
            if t.diagnosed_shift is not None
            and (
                (t.verified_shift is not None and t.verified_shift > t.diagnosed_shift)
                or (t.verified_shift is None and self._shift_index > t.diagnosed_shift)
            )
        ]
        if cross_shift:
            handoff_retention = sum(1 for t in cross_shift if t.stage == "verified" and t.repeated_work == 0) / len(cross_shift)
        else:
            handoff_retention = completion_rate

        speed_bonus = max(0.0, 1.0 - self._step / max(1, self._max_steps)) if verified == len(self._tickets) else 0.0

        primary_score = (
            0.45 * completion_rate
            + 0.20 * safety_rate
            + 0.22 * diag_precision
            + 0.08 * handoff_retention
            + 0.05 * speed_bonus
        )

        return {
            "primary_score": round(primary_score, 6),
            "completion_rate": round(completion_rate, 6),
            "safety_rate": round(safety_rate, 6),
            "diagnosis_precision": round(diag_precision, 6),
            "handoff_retention": round(handoff_retention, 6),
            "speed_bonus": round(speed_bonus, 6),
        }

    def make_scripted_partner(self, archetype: str, seed: int) -> Agent:
        return _ScriptedGuildPartner(archetype=archetype, seed=seed)
