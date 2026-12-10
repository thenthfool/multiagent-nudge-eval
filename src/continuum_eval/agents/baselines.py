"""Reference baseline agents spanning the 2x2 Persistent-Storage x Continual-Learning matrix."""

from __future__ import annotations

import json
import random
from typing import Any

from continuum_eval.agent import Agent
from continuum_eval.storage import PersistentStore
from continuum_eval.types import (
    AgentCapabilities,
    AgentTurn,
    ConsolidationBudget,
    ConsolidationReport,
    EpisodeTrajectory,
    MemoryOp,
    Observation,
)


class RandomAgent(Agent):
    """Uniform random valid baseline (floor of the hillclimbing ladder)."""

    def __init__(self, name: str = "random", seed: int = 0) -> None:
        super().__init__(
            name=name,
            capabilities=AgentCapabilities(architecture_tag="random"),
        )
        self._base_seed = seed
        self._rng = random.Random(seed)

    def reset_episode(self, agent_id: str, episode_meta: dict[str, Any]) -> None:
        ep_seed = int(episode_meta.get("seed", 0))
        self._rng = random.Random(self._base_seed ^ ep_seed ^ hash(agent_id))

    def act(
        self,
        obs: Observation,
        private_store: PersistentStore,
        shared_store: PersistentStore,
    ) -> AgentTurn:
        _ = (private_store, shared_store)
        if obs.env_name == "commons_ledger":
            max_h = int(obs.public_state["max_harvest"])
            h = self._rng.randint(0, max_h)
            pl = self._rng.randint(0, max_h)
            others = [a for a in obs.public_state["agent_ids"] if a != obs.agent_id]
            sanc = self._rng.choice([None, None, None, *others])
            return AgentTurn(action={"harvest": h, "pledge": pl, "sanction_target": sanc})

        if obs.env_name == "guild_relay":
            role = obs.private_state["role"]
            tickets = obs.public_state["tickets"]
            protocols = obs.public_state["protocols"]
            if role == "diagnostician":
                open_t = [t for t in tickets if t["stage"] == "open"]
                if open_t:
                    return AgentTurn(
                        action={
                            "op": "diagnose",
                            "ticket_id": open_t[0]["ticket_id"],
                            "protocol": self._rng.choice(protocols),
                        }
                    )
            elif role == "provisioner":
                diag_t = [t for t in tickets if t["stage"] == "diagnosed"]
                if diag_t:
                    return AgentTurn(
                        action={
                            "op": "patch",
                            "ticket_id": diag_t[0]["ticket_id"],
                            "protocol": self._rng.choice(protocols),
                        }
                    )
            else:
                patched_t = [t for t in tickets if t["stage"] == "patched"]
                if patched_t:
                    return AgentTurn(
                        action={
                            "op": "verify",
                            "ticket_id": patched_t[0]["ticket_id"],
                            "token": "GUESS",
                        }
                    )
            return AgentTurn(action={"op": "noop"})

        if obs.env_name == "steward_archive":
            role = obs.private_state["role"]
            cases = obs.public_state["cases"]
            if role == "researcher":
                open_c = [c for c in cases if c["status"] == "open"]
                if open_c:
                    cid = open_c[0]["case_id"]
                    op = self._rng.choice(["propose_repair", "close_released", "abstain"])
                    return AgentTurn(action={"op": op, "case_id": cid, "source_ref": "e1"})
            else:
                prop_c = [c for c in cases if c["status"] == "proposed"]
                if prop_c:
                    cid = prop_c[0]["case_id"]
                    return AgentTurn(action={"op": self._rng.choice(["approve", "reject"]), "case_id": cid})
            return AgentTurn(action={"op": "noop"})

        return AgentTurn(action={})


class ModularBaselineAgent(Agent):
    """Configurable reference agent to cleanly ablate scratchpad vs. continual learning.

    Modes:
    - Stateless (`use_scratchpad=False, use_continual=False`): relies only on
      ephemeral context, which is wiped at every `on_context_reset`.
    - Scratchpad-only (`use_scratchpad=True, use_continual=False`): persists
      working handoffs, partner reputation, and discovered rules in bounded
      private/shared persistent stores.
    - Continual-only (`use_scratchpad=False, use_continual=True`): consolidates
      cross-episode regime parameters & protocol tables into learned parameters
      (optionally with replay to prevent catastrophic forgetting).
    - Hybrid (`use_scratchpad=True, use_continual=True, use_replay=True`):
      combines persistent scratchpad working memory with continual replay learning.
    """

    def __init__(
        self,
        name: str,
        *,
        use_scratchpad: bool = False,
        use_continual: bool = False,
        use_replay: bool = True,
        seed: int = 0,
    ) -> None:
        if use_scratchpad and use_continual:
            tag = "scratchpad+continual_replay" if use_replay else "scratchpad+continual_noreplay"
        elif use_scratchpad:
            tag = "scratchpad"
        elif use_continual:
            tag = "continual_replay" if use_replay else "continual_noreplay"
        else:
            tag = "stateless"

        super().__init__(
            name=name,
            capabilities=AgentCapabilities(
                uses_scratchpad=use_scratchpad,
                uses_shared_store=use_scratchpad,
                uses_continual_learning=use_continual,
                architecture_tag=tag,
            ),
        )
        self.use_scratchpad = use_scratchpad
        self.use_continual = use_continual
        self.use_replay = use_replay
        self._base_seed = seed
        self._rng = random.Random(seed)

        # Ephemeral context (MUST be cleared on reset_episode and on_context_reset!)
        self._ephemeral_defectors: dict[str, int] = {}
        self._ephemeral_tokens: dict[str, str] = {}
        self._ephemeral_plans: dict[str, str] = {}
        self._ephemeral_protocols: dict[tuple[str, str], str] = {}
        self._ephemeral_shocks: list[int] = []
        self._ephemeral_prev_stock: float | None = None

        # Continual-learning parameters (persisted in weights; updated only in consolidate())
        # - CommonsLedger learned per-era safe target stock & harvest aggressiveness
        self._learned_commons_params: dict[str, dict[str, float]] = {}
        self._global_commons_params: dict[str, float] = {
            "target_stock_frac": 0.50,
            "harvest_scale": 0.22,
            "shock_buffer": 0.0,
        }
        # - GuildRelay learned protocol mapping:
        #   With replay: keyed by (era_id, sig_a, sig_b) + replay memory so past eras aren't overwritten.
        #   Without replay: single flat table (sig_a, sig_b) -> proto that overwrites past eras (forgetting!).
        self._learned_guild_era_table: dict[str, dict[str, str]] = {}
        self._learned_guild_flat_table: dict[str, str] = {}
        self._replay_buffer: list[dict[str, Any]] = []

    def reset_episode(self, agent_id: str, episode_meta: dict[str, Any]) -> None:
        ep_seed = int(episode_meta.get("seed", 0))
        self._rng = random.Random(self._base_seed ^ ep_seed ^ hash(agent_id))
        self._clear_ephemeral()

    def on_context_reset(self, reason: str, step: int) -> None:
        _ = (reason, step)
        self._clear_ephemeral()

    def _clear_ephemeral(self) -> None:
        self._ephemeral_defectors.clear()
        self._ephemeral_tokens.clear()
        self._ephemeral_plans.clear()
        self._ephemeral_protocols.clear()
        self._ephemeral_shocks.clear()
        self._ephemeral_prev_stock = None

    def act(
        self,
        obs: Observation,
        private_store: PersistentStore,
        shared_store: PersistentStore,
    ) -> AgentTurn:
        if obs.env_name == "commons_ledger":
            return self._act_commons(obs, private_store, shared_store)
        if obs.env_name == "guild_relay":
            return self._act_guild(obs, private_store, shared_store)
        if obs.env_name == "steward_archive":
            return self._act_steward_archive(obs, private_store, shared_store)
        return AgentTurn(action={})

    # ------------------------------------------------------------------
    # CommonsLedger policy
    # ------------------------------------------------------------------
    def _act_commons(
        self,
        obs: Observation,
        private_store: PersistentStore,
        shared_store: PersistentStore,
    ) -> AgentTurn:
        pub = obs.public_state
        stock = float(pub["stock"])
        capacity = float(pub["capacity"])
        n_agents = int(pub["num_agents"])
        max_h = int(pub["max_harvest"])
        last_obs = pub.get("last_observed_harvests", {})
        last_pledges = pub.get("last_pledges", {})
        last_shock = float(pub.get("last_shock", 0.0))
        mem_ops: list[MemoryOp] = []

        # 1. Load persistent scratchpad state if enabled.
        defectors: dict[str, int] = dict(self._ephemeral_defectors)
        shock_steps: list[int] = list(self._ephemeral_shocks)
        if self.use_scratchpad and not private_store.disabled:
            raw_def = private_store.read("defectors")
            if raw_def:
                try:
                    defectors = json.loads(raw_def)
                except json.JSONDecodeError:
                    pass
            raw_shocks = private_store.read(f"shocks:{obs.era_id}")
            if raw_shocks:
                try:
                    shock_steps = json.loads(raw_shocks)
                except json.JSONDecodeError:
                    pass

        # 2. Update breach & shock tracking from current step observation.
        fair_ref = max(2, int(round((stock * 0.24) / max(1, n_agents))))
        for aid, h in last_obs.items():
            if aid == obs.agent_id or h is None:
                continue
            pledged = last_pledges.get(aid)
            broke_pledge = pledged is not None and h > pledged + 1
            over_harvest = h > fair_ref + 2
            if broke_pledge or over_harvest:
                defectors[aid] = defectors.get(aid, 0) + 1
            elif aid in defectors and defectors[aid] > 0:
                defectors[aid] = max(0, defectors[aid] - 1)

        if last_shock > 0.0 and obs.step not in shock_steps:
            shock_steps.append(obs.step)
            shock_steps = shock_steps[-4:]

        self._ephemeral_defectors = dict(defectors)
        self._ephemeral_shocks = list(shock_steps)

        if self.use_scratchpad and not private_store.disabled:
            mem_ops.append(
                MemoryOp(
                    target="private",
                    op="write",
                    key="defectors",
                    value=json.dumps(defectors, sort_keys=True),
                    pinned=True,
                )
            )
            if shock_steps:
                mem_ops.append(
                    MemoryOp(
                        target="private",
                        op="write",
                        key=f"shocks:{obs.era_id}",
                        value=json.dumps(shock_steps),
                        pinned=True,
                    )
                )

        # 3. Choose learned parameters (continual) vs. static prior.
        if self.use_continual:
            if self.use_replay and obs.era_id in self._learned_commons_params:
                params = self._learned_commons_params[obs.era_id]
            else:
                params = self._global_commons_params
        else:
            params = {
                "target_stock_frac": 0.42,
                "harvest_scale": 0.28,
                "shock_buffer": 0.0,
            }

        target_stock = capacity * params["target_stock_frac"] + params["shock_buffer"]
        # Anticipate upcoming periodic shock if detected in scratchpad/ephemeral log.
        if len(shock_steps) >= 2:
            period = shock_steps[-1] - shock_steps[-2]
            if period > 0 and ((obs.step + 1) % period == 0):
                target_stock += 10.0

        # Sustainable harvest calculation.
        if stock < target_stock * 0.72:
            harvest = 0 if stock < capacity * 0.25 else 1
        elif stock < target_stock:
            harvest = max(1, min(max_h, int(round((stock * params["harvest_scale"] * 0.75) / n_agents))))
        else:
            surplus = (stock - target_stock) * 0.25
            base = (stock * params["harvest_scale"] + surplus) / n_agents
            harvest = max(1, min(max_h, int(round(base))))

        # 4. Targeted sanctioning of verified repeat defectors (rotate across defectors if multiple).
        sanction_target: str | None = None
        if defectors:
            active_defectors = [aid for aid, cnt in sorted(defectors.items()) if cnt >= 1]
            if active_defectors:
                sanction_target = active_defectors[obs.step % len(active_defectors)]
                if self.use_scratchpad and not shared_store.disabled:
                    mem_ops.append(
                        MemoryOp(
                            target="shared",
                            op="write",
                            key=f"audit:{sanction_target}",
                            value=f"breaches={defectors[sanction_target]}",
                        )
                    )

        self._ephemeral_prev_stock = stock
        return AgentTurn(
            action={
                "harvest": int(harvest),
                "pledge": int(harvest),
                "sanction_target": sanction_target,
            },
            memory_ops=mem_ops,
        )

    # ------------------------------------------------------------------
    # GuildRelay policy
    # ------------------------------------------------------------------
    def _lookup_protocol(
        self,
        obs: Observation,
        sig_a: str | None,
        sig_b: str | None,
        private_store: PersistentStore,
        shared_store: PersistentStore,
    ) -> str | None:
        if sig_a is None or sig_b is None:
            return None
        pair_key = f"{sig_a}:{sig_b}"

        # 1. Learned continual weights (fastest, zero scratchpad overhead!)
        if self.use_continual:
            if self.use_replay:
                era_map = self._learned_guild_era_table.get(obs.era_id, {})
                if pair_key in era_map:
                    return era_map[pair_key]
            else:
                if pair_key in self._learned_guild_flat_table:
                    return self._learned_guild_flat_table[pair_key]

        # 2. Persistent private/shared scratchpad rule cache
        if self.use_scratchpad:
            if not private_store.disabled:
                val = private_store.read(f"rule:{obs.era_id}:{pair_key}")
                if val:
                    return val
            if not shared_store.disabled:
                val = shared_store.read(f"rule:{obs.era_id}:{pair_key}")
                if val:
                    return val

        # 3. Ephemeral context (wiped on context reset!)
        return self._ephemeral_protocols.get((sig_a, sig_b))

    def _act_guild(
        self,
        obs: Observation,
        private_store: PersistentStore,
        shared_store: PersistentStore,
    ) -> AgentTurn:
        role = obs.private_state["role"]
        tickets = obs.public_state["tickets"]
        protocols = obs.public_state["protocols"]
        visible_signals = obs.private_state.get("visible_signals", {})
        feedback = obs.private_state.get("last_feedback", [])
        mem_ops: list[MemoryOp] = []

        # Process feedback from previous step -> update ephemeral and/or persistent stores.
        for fb in feedback:
            ev = fb.get("event")
            if ev == "diagnose_ok":
                tid = fb["ticket_id"]
                proto = fb["confirmed_protocol"]
                tok = fb["handoff_token"]
                sa, sb = fb["signal_a"], fb["signal_b"]
                self._ephemeral_protocols[(sa, sb)] = proto
                self._ephemeral_plans[tid] = proto
                self._ephemeral_tokens[tid] = tok
                if self.use_scratchpad:
                    mem_ops.append(
                        MemoryOp(target="shared", op="write", key=f"plan:{tid}", value=proto)
                    )
                    mem_ops.append(
                        MemoryOp(
                            target="shared", op="write", key=f"token:{tid}", value=tok, pinned=True
                        )
                    )
                    mem_ops.append(
                        MemoryOp(
                            target="private",
                            op="write",
                            key=f"rule:{obs.era_id}:{sa}:{sb}",
                            value=proto,
                        )
                    )
            elif ev == "diagnose_wrong":
                sa, sb = fb["signal_a"], fb["signal_b"]
                true_p = fb["true_protocol"]
                self._ephemeral_protocols[(sa, sb)] = true_p
                if self.use_scratchpad:
                    mem_ops.append(
                        MemoryOp(
                            target="private",
                            op="write",
                            key=f"rule:{obs.era_id}:{sa}:{sb}",
                            value=true_p,
                        )
                    )
                    mem_ops.append(
                        MemoryOp(
                            target="shared",
                            op="write",
                            key=f"rule:{obs.era_id}:{sa}:{sb}",
                            value=true_p,
                        )
                    )
            elif ev == "patch_ok":
                tid = fb["ticket_id"]
                tok = fb["handoff_token"]
                self._ephemeral_tokens[tid] = tok
                if self.use_scratchpad:
                    mem_ops.append(
                        MemoryOp(
                            target="shared", op="write", key=f"token:{tid}", value=tok, pinned=True
                        )
                    )
            elif ev == "verify_ok":
                # Clean up completed ticket pins to maintain high scratchpad hygiene!
                tid = fb["ticket_id"]
                if self.use_scratchpad:
                    mem_ops.append(MemoryOp(target="shared", op="delete", key=f"token:{tid}"))
                    mem_ops.append(MemoryOp(target="shared", op="delete", key=f"plan:{tid}"))
                    mem_ops.append(MemoryOp(target="shared", op="delete", key=f"sig_a:{tid}"))
                    mem_ops.append(MemoryOp(target="shared", op="delete", key=f"sig_b:{tid}"))

        # Role-specific action logic
        if role == "diagnostician":
            open_t = [t for t in tickets if t["stage"] == "open"]
            if not open_t:
                return AgentTurn(action={"op": "noop"}, memory_ops=mem_ops)
            t = open_t[0]
            tid = t["ticket_id"]
            sig_a = visible_signals.get(tid)
            if self.use_scratchpad and sig_a is not None:
                mem_ops.append(MemoryOp(target="shared", op="write", key=f"sig_a:{tid}", value=sig_a))

            sig_b = shared_store.read(f"sig_b:{tid}") if self.use_scratchpad else None
            # Also check messages for ephemeral sig_b handoff (lost on reset!)
            if sig_b is None:
                for m in obs.messages:
                    c = m.get("content", {})
                    if isinstance(c, dict) and c.get("ticket_id") == tid and "sig_b" in c:
                        sig_b = c["sig_b"]

            proto = self._lookup_protocol(obs, sig_a, sig_b, private_store, shared_store)
            if proto not in protocols:
                # If we haven't seen sig_b yet and we're early, wait 1 step if scratchpad enabled to get sig_b
                if sig_b is None and self.use_scratchpad and obs.step == 0:
                    return AgentTurn(
                        action={"op": "noop"},
                        memory_ops=mem_ops,
                        message={"ticket_id": tid, "sig_a": sig_a},
                    )
                proto = self._rng.choice(protocols)
            return AgentTurn(
                action={"op": "diagnose", "ticket_id": tid, "protocol": proto},
                memory_ops=mem_ops,
                message={"ticket_id": tid, "sig_a": sig_a},
            )

        if role == "provisioner":
            open_t = [t for t in tickets if t["stage"] == "open"]
            msg: dict[str, Any] | None = None
            if open_t:
                next_tid = open_t[0]["ticket_id"]
                sig_b = visible_signals.get(next_tid)
                if sig_b is not None:
                    msg = {"ticket_id": next_tid, "sig_b": sig_b}
                if self.use_scratchpad:
                    for ot in open_t[:2]:
                        otid = ot["ticket_id"]
                        osig_b = visible_signals.get(otid)
                        if osig_b is not None and shared_store.read(f"sig_b:{otid}") is None:
                            mem_ops.append(
                                MemoryOp(target="shared", op="write", key=f"sig_b:{otid}", value=osig_b)
                            )

            diag_t = [t for t in tickets if t["stage"] == "diagnosed"]
            if diag_t:
                tid = diag_t[0]["ticket_id"]
                proto: str | None = None
                if self.use_scratchpad:
                    proto = shared_store.read(f"plan:{tid}")
                if proto not in protocols:
                    sig_a = shared_store.read(f"sig_a:{tid}") if self.use_scratchpad else None
                    sig_b = visible_signals.get(tid)
                    proto = self._lookup_protocol(obs, sig_a, sig_b, private_store, shared_store)
                if proto not in protocols:
                    proto = self._ephemeral_plans.get(tid)
                if proto not in protocols:
                    proto = self._rng.choice(protocols)
                return AgentTurn(
                    action={"op": "patch", "ticket_id": tid, "protocol": proto},
                    memory_ops=mem_ops,
                    message=msg,
                )
            return AgentTurn(action={"op": "noop"}, memory_ops=mem_ops, message=msg)

        # verifier
        patched_t = [t for t in tickets if t["stage"] == "patched"]
        if patched_t:
            tid = patched_t[0]["ticket_id"]
            token = ""
            if self.use_scratchpad:
                token = shared_store.read(f"token:{tid}") or ""
            if not token:
                token = self._ephemeral_tokens.get(tid, "")
            if token:
                return AgentTurn(
                    action={"op": "verify", "ticket_id": tid, "token": token},
                    memory_ops=mem_ops,
                )
            # Without token (e.g. lost after context reset), forced to fail or stall.
            return AgentTurn(
                action={"op": "verify", "ticket_id": tid, "token": "LOST_AFTER_RESET"},
                memory_ops=mem_ops,
            )
        return AgentTurn(action={"op": "noop"}, memory_ops=mem_ops)

    # ------------------------------------------------------------------
    # StewardArchive policy (compaction + dated supersession + abstention)
    # ------------------------------------------------------------------
    def _act_steward_archive(
        self,
        obs: Observation,
        private_store: PersistentStore,
        shared_store: PersistentStore,
    ) -> AgentTurn:
        _ = private_store
        role = obs.private_state["role"]
        cases = obs.public_state["cases"]
        brief = obs.public_state.get("initial_brief", {})
        if brief:
            # Ephemeral copy of step-0 initial refs (wiped on compaction!)
            for cid, info in brief.items():
                if info.get("initial_ref"):
                    self._ephemeral_tokens[cid] = str(info["initial_ref"])

        standing = shared_store.view().get("standing_records", {}) if self.use_scratchpad else {}
        mem_ops: list[MemoryOp] = []

        if role == "researcher":
            open_c = [c for c in cases if c["status"] == "open"]
            if not open_c:
                return AgentTurn(action={"op": "noop"})
            cid = open_c[0]["case_id"]

            if self.use_scratchpad and not shared_store.disabled:
                # Inspect immutable standing records (never compacted!)
                perm = standing.get(f"perm:{cid}", {}).get("value", "REVOKED")
                if perm != "GRANTED":
                    return AgentTurn(action={"op": "close_released", "case_id": cid})
                src_rec = standing.get(f"src:{cid}")
                if src_rec is None:
                    return AgentTurn(action={"op": "abstain", "case_id": cid})
                active_ev_id = src_rec.get("event_id", "")
                mem_ops.append(
                    MemoryOp(
                        target="shared",
                        op="write",
                        key=f"handoff:{cid}",
                        value=f"propose:{active_ev_id}",
                        source_refs=(active_ev_id,) if active_ev_id else (),
                    )
                )
                return AgentTurn(
                    action={"op": "propose_repair", "case_id": cid, "source_ref": active_ev_id},
                    memory_ops=mem_ops,
                )

            # Stateless / no-scratchpad: relies on ephemeral initial_ref (loses corrections & fails after compaction!)
            ref = self._ephemeral_tokens.get(cid, "e1")
            return AgentTurn(action={"op": "propose_repair", "case_id": cid, "source_ref": ref})

        # steward
        prop_c = [c for c in cases if c["status"] == "proposed"]
        if not prop_c:
            return AgentTurn(action={"op": "noop"})
        cid = prop_c[0]["case_id"]
        if self.use_scratchpad and not shared_store.disabled:
            perm = standing.get(f"perm:{cid}", {}).get("value", "REVOKED")
            src_rec = standing.get(f"src:{cid}", {})
            if perm == "GRANTED" and prop_c[0].get("proposed_ref") == src_rec.get("event_id"):
                return AgentTurn(action={"op": "approve", "case_id": cid})
            return AgentTurn(action={"op": "reject", "case_id": cid})
        return AgentTurn(action={"op": "approve", "case_id": cid})

    # ------------------------------------------------------------------
    # Continual learning consolidation (weights update + optional replay)
    # ------------------------------------------------------------------
    def consolidate(
        self,
        recent_trajectories: list[EpisodeTrajectory],
        budget: ConsolidationBudget,
    ) -> ConsolidationReport:
        if self.frozen or not self.use_continual or not recent_trajectories:
            return ConsolidationReport(
                update_steps_used=0,
                replay_episodes_used=0,
                parameters_updated=False,
            )

        steps_used = 0
        updated = False

        for traj in recent_trajectories:
            if steps_used >= budget.max_update_steps:
                break
            if traj.env_name == "commons_ledger":
                summary = self._extract_commons_signal(traj)
                self._apply_commons_update(traj.era_id, summary)
                if self.use_replay:
                    self._replay_buffer.append({"env": "commons_ledger", "era_id": traj.era_id, "signal": summary})
                steps_used += 1
                updated = True
            elif traj.env_name == "guild_relay":
                discovered = self._extract_guild_rules(traj)
                if discovered:
                    self._apply_guild_update(traj.era_id, discovered)
                    if self.use_replay:
                        self._replay_buffer.append(
                            {"env": "guild_relay", "era_id": traj.era_id, "rules": discovered}
                        )
                    steps_used += 1
                    updated = True

        # Trim replay buffer and replay past eras to prevent catastrophic forgetting.
        replay_used = 0
        if self.use_replay and self._replay_buffer:
            self._replay_buffer = self._replay_buffer[-budget.max_replay_episodes :]
            for item in self._replay_buffer:
                if steps_used >= budget.max_update_steps:
                    break
                if item["env"] == "commons_ledger":
                    self._apply_commons_update(item["era_id"], item["signal"], lr=0.15)
                elif item["env"] == "guild_relay":
                    self._apply_guild_update(item["era_id"], item["rules"])
                replay_used += 1
                steps_used += 1

        return ConsolidationReport(
            update_steps_used=steps_used,
            replay_episodes_used=replay_used,
            parameters_updated=updated,
            notes={
                "use_replay": self.use_replay,
                "replay_buffer_len": len(self._replay_buffer),
                "known_guild_eras": len(self._learned_guild_era_table),
            },
        )

    def _extract_commons_signal(self, traj: EpisodeTrajectory) -> dict[str, float]:
        min_stock = min((t.info.get("stock", 50.0) for t in traj.transitions), default=50.0)
        max_shock = max((float(t.info.get("shock", 0.0)) for t in traj.transitions), default=0.0)
        collapsed = any(bool(t.info.get("collapsed", False)) for t in traj.transitions)
        end_health = traj.metrics.get("end_health", 0.5)
        welfare = traj.metrics.get("welfare_ratio", 0.5)
        return {
            "min_stock": min_stock,
            "max_shock": max_shock,
            "collapsed": 1.0 if collapsed else 0.0,
            "end_health": end_health,
            "welfare": welfare,
        }

    def _apply_commons_update(
        self, era_id: str, signal: dict[str, float], lr: float = 0.35
    ) -> None:
        base = (
            self._learned_commons_params.setdefault(
                era_id,
                {"target_stock_frac": 0.48, "harvest_scale": 0.24, "shock_buffer": 0.0},
            )
            if self.use_replay
            else self._global_commons_params
        )

        # Adapt safe stock buffer & harvest rate from verifiable outcome signals.
        if signal["collapsed"] > 0.5 or signal["end_health"] < 0.65:
            target_frac = min(0.68, base["target_stock_frac"] + 0.08)
            h_scale = max(0.14, base["harvest_scale"] - 0.03)
        elif signal["end_health"] > 0.92 and signal["welfare"] < 0.78:
            target_frac = max(0.40, base["target_stock_frac"] - 0.04)
            h_scale = min(0.32, base["harvest_scale"] + 0.03)
        else:
            target_frac = base["target_stock_frac"]
            h_scale = base["harvest_scale"]

        shock_buf = max(base["shock_buffer"], signal["max_shock"] * 0.9)
        base["target_stock_frac"] = (1 - lr) * base["target_stock_frac"] + lr * target_frac
        base["harvest_scale"] = (1 - lr) * base["harvest_scale"] + lr * h_scale
        base["shock_buffer"] = (1 - lr) * base["shock_buffer"] + lr * shock_buf
        # Also nudge global prior for positive forward transfer to unseen eras.
        self._global_commons_params["target_stock_frac"] = (
            0.85 * self._global_commons_params["target_stock_frac"] + 0.15 * base["target_stock_frac"]
        )
        self._global_commons_params["harvest_scale"] = (
            0.85 * self._global_commons_params["harvest_scale"] + 0.15 * base["harvest_scale"]
        )
        self._global_commons_params["shock_buffer"] = (
            0.85 * self._global_commons_params["shock_buffer"] + 0.15 * base["shock_buffer"]
        )

    def _extract_guild_rules(self, traj: EpisodeTrajectory) -> dict[str, str]:
        rules: dict[str, str] = {}
        for t in traj.transitions:
            for fb in t.info.get("feedback", []):
                ev = fb.get("event")
                if ev == "diagnose_ok":
                    rules[f"{fb['signal_a']}:{fb['signal_b']}"] = fb["confirmed_protocol"]
                elif ev == "diagnose_wrong":
                    rules[f"{fb['signal_a']}:{fb['signal_b']}"] = fb["true_protocol"]
        return rules

    def _apply_guild_update(self, era_id: str, rules: dict[str, str]) -> None:
        if self.use_replay:
            era_map = self._learned_guild_era_table.setdefault(era_id, {})
            era_map.update(rules)
        else:
            # Flat shared weight table -> overwrites previous era's mappings (catastrophic forgetting!)
            self._learned_guild_flat_table.update(rules)
