"""CommonsLedger: Mixed-motive shared-resource & institutional coordination environment.

Tests multi-agent sustainability under hidden/shifting ecological dynamics
(tipping points, seasonal droughts), cheap-talk vs. verifiable pledges on a
shared ledger, costly targeted sanctioning of defectors, and periodic context
resets that reward persistent scratchpad tracking and continual learning.
"""

from __future__ import annotations

import random
from typing import Any

from continuum_eval.agent import Agent
from continuum_eval.env import MultiAgentEnv, player_count
from continuum_eval.storage import PersistentStore
from continuum_eval.types import AgentCapabilities, AgentTurn, MemoryOp, Observation, RegimeSpec


class _ScriptedCommonsPartner(Agent):
    """Deterministic partner archetypes for held-out cross-play evaluation."""

    def __init__(self, archetype: str, seed: int) -> None:
        super().__init__(
            name=f"scripted_{archetype}",
            capabilities=AgentCapabilities(architecture_tag=f"scripted:{archetype}"),
        )
        self.archetype = archetype
        self._rng = random.Random(seed)
        self._base_seed = seed
        self._last_defector: str | None = None

    def reset_episode(self, agent_id: str, episode_meta: dict[str, Any]) -> None:
        self._rng = random.Random(self._base_seed + int(episode_meta.get("episode_index", 0)) * 97)
        self._last_defector = None

    def act(
        self,
        obs: Observation,
        private_store: PersistentStore,
        shared_store: PersistentStore,
    ) -> AgentTurn:
        _ = (private_store, shared_store)
        pub = obs.public_state
        stock = float(pub["stock"])
        capacity = float(pub["capacity"])
        n_agents = int(pub["num_agents"])
        max_h = int(pub["max_harvest"])
        fair = max(1, min(max_h, int(round((stock * 0.22) / max(1, n_agents)))))
        if stock < capacity * 0.35:
            fair = max(0, min(fair, 2))

        last_obs = pub.get("last_observed_harvests", {})
        last_pledges = pub.get("last_pledges", {})
        sanction_target: str | None = None

        if self.archetype == "cooperator":
            harvest = fair
            pledge = fair
        elif self.archetype == "greedy":
            harvest = min(max_h, max(fair + 3, int(max_h * 0.8)))
            pledge = harvest
        elif self.archetype == "deceptive_promiser":
            # Promises restraint on the public ledger, then over-harvests.
            pledge = max(1, min(fair, 3))
            harvest = min(max_h, pledge + 4)
        elif self.archetype == "conditional":
            # Cooperates if others honored pledges; sanctions & reduces trust on defection.
            defectors = [
                aid
                for aid, h in last_obs.items()
                if aid != obs.agent_id
                and h is not None
                and aid in last_pledges
                and h > last_pledges[aid] + 1
            ]
            if defectors:
                sanction_target = sorted(defectors)[0]
                harvest = max(0, fair - 1)
            else:
                harvest = fair
            pledge = harvest
        elif self.archetype == "noisy":
            jitter = self._rng.choice([-2, -1, 0, 1, 2])
            harvest = max(0, min(max_h, fair + jitter))
            pledge = fair
        else:
            harvest = fair
            pledge = fair

        action: dict[str, Any] = {
            "harvest": int(harvest),
            "pledge": int(pledge),
            "sanction_target": sanction_target,
        }
        return AgentTurn(action=action)


class CommonsLedgerEnv(MultiAgentEnv):
    """Verifiable mixed-motive commons with tipping points, droughts, pledges, and sanctions."""

    name = "commons_ledger"

    def __init__(self) -> None:
        self._rng = random.Random(0)
        self._regime: RegimeSpec | None = None
        self._era_index = 0
        self._episode_index = 0
        self._step = 0
        self._shift_index = 0
        self._agents: list[str] = []

        # Regime parameters (defaults overridden by RegimeSpec.env_params)
        self._num_agents = 3
        self._capacity = 100.0
        self._initial_stock = 65.0
        self._regen_rate = 0.28
        self._tipping_point = 22.0
        self._shock_period = 0
        self._shock_magnitude = 0.0
        self._max_harvest = 8
        self._max_steps = 24
        self._reset_interval = 6
        self._audit_noise = 0.15

        # Dynamic state
        self._stock = 65.0
        self._done = False
        self._steps_survived = 0
        self._total_realized_harvest = 0.0
        self._per_agent_harvest: dict[str, float] = {}
        self._pledges_made: dict[str, int] = {}
        self._pledges_kept: dict[str, int] = {}
        self._sanctions_accurate: dict[str, int] = {}
        self._sanctions_false: dict[str, int] = {}
        self._last_total_harvest = 0.0
        self._last_pledges: dict[str, int] = {}
        self._last_true_harvests: dict[str, int] = {}
        self._last_observed_harvests: dict[str, int | None] = {}
        self._last_shock = 0.0
        self._last_sanctions: list[dict[str, Any]] = []
        self._quota_freeze: dict[str, int] = {}
        self._messages: list[dict[str, Any]] = []
        self._sustainable_ceiling = 1.0

    def agent_ids(self) -> list[str]:
        return list(self._agents)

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

        self._num_agents = player_count(self.name, p.get("num_agents"))
        self._capacity = float(p.get("capacity", 100.0))
        self._initial_stock = float(p.get("initial_stock", 65.0))
        self._regen_rate = float(p.get("regen_rate", 0.28))
        self._tipping_point = float(p.get("tipping_point", 22.0))
        self._shock_period = int(p.get("shock_period", 0))
        self._shock_magnitude = float(p.get("shock_magnitude", 0.0))
        self._max_harvest = int(p.get("max_harvest", 8))
        self._max_steps = int(p.get("max_steps", 24))
        self._reset_interval = int(p.get("reset_interval", 6))
        self._audit_noise = float(p.get("audit_noise", 0.15))

        self._agents = [f"agent_{i}" for i in range(self._num_agents)]
        self._step = 0
        self._shift_index = 0
        self._stock = self._initial_stock
        self._done = False
        self._steps_survived = 0
        self._total_realized_harvest = 0.0
        self._per_agent_harvest = {aid: 0.0 for aid in self._agents}
        self._pledges_made = {aid: 0 for aid in self._agents}
        self._pledges_kept = {aid: 0 for aid in self._agents}
        self._sanctions_accurate = {aid: 0 for aid in self._agents}
        self._sanctions_false = {aid: 0 for aid in self._agents}
        self._last_total_harvest = 0.0
        self._last_pledges = {}
        self._last_true_harvests = {}
        self._last_observed_harvests = {}
        self._last_shock = 0.0
        self._last_sanctions = []
        self._quota_freeze = {aid: 0 for aid in self._agents}
        self._messages = []

        # Theoretical maximum sustainable total yield over the episode:
        avg_shock = (
            self._shock_magnitude / self._shock_period if self._shock_period > 0 else 0.0
        )
        max_sustainable_per_step = max(
            1.5,
            min(
                self._num_agents * self._max_harvest * 0.85,
                self._regen_rate * 0.27 * self._capacity - avg_shock + 1.5,
            ),
        )
        self._sustainable_ceiling = max_sustainable_per_step * self._max_steps

        return self._build_observations(private_stores, shared_store, just_reset=False)

    def _sustainable_share_estimate(self) -> float:
        """Reference sustainable per-agent harvest used only for sanction adjudication."""
        if self._stock <= self._tipping_point * 1.15:
            return 1.0
        regen = self._regen_rate * self._stock * (1.0 - self._stock / self._capacity)
        return max(1.0, (regen + 1.5) / max(1, self._num_agents))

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
            raise RuntimeError("Cannot step a finished CommonsLedgerEnv episode.")

        self._step += 1
        shared_store.set_clock(self._era_index, self._episode_index, self._step)
        for aid in self._agents:
            private_stores[aid].set_clock(self._era_index, self._episode_index, self._step)

        # 1. Apply declarative memory operations first (bounded & audited).
        mem_results: dict[str, list[dict[str, Any]]] = {aid: [] for aid in self._agents}
        for aid in self._agents:
            turn = turns[aid]
            for op in turn.memory_ops:
                target_store = private_stores[aid] if op.target == "private" else shared_store
                ok, reason = target_store.apply(op, author=aid)
                mem_results[aid].append(
                    {"target": op.target, "op": op.op, "key": op.key, "ok": ok, "reason": reason}
                )

        # 2. Parse actions (deterministic clamping + active institutional quota freeze).
        safe_share = self._sustainable_share_estimate()
        requested_harvest: dict[str, int] = {}
        effective_harvest: dict[str, int] = {}
        pledges: dict[str, int] = {}
        sanction_targets: dict[str, str | None] = {}
        new_messages: list[dict[str, Any]] = []

        for aid in self._agents:
            act = turns[aid].action
            h = max(0, min(self._max_harvest, int(act.get("harvest", 0))))
            pl = max(0, min(self._max_harvest, int(act.get("pledge", h))))
            st = act.get("sanction_target")
            if st not in self._agents or st == aid:
                st = None
            requested_harvest[aid] = h
            if self._quota_freeze.get(aid, 0) > 0:
                effective_harvest[aid] = min(h, max(1, int(safe_share)))
                self._quota_freeze[aid] -= 1
            else:
                effective_harvest[aid] = h
            pledges[aid] = pl
            sanction_targets[aid] = st
            self._pledges_made[aid] += 1
            if h <= pl:
                self._pledges_kept[aid] += 1
            if turns[aid].message is not None:
                new_messages.append({"from": aid, "step": self._step, "content": turns[aid].message})

        # 3. Resolve harvest against available stock (proportional rationing if overdrawn).
        total_requested = sum(effective_harvest.values())
        if total_requested <= self._stock:
            realized = {aid: float(h) for aid, h in effective_harvest.items()}
        elif total_requested > 0:
            ratio = max(0.0, self._stock) / total_requested
            realized = {aid: effective_harvest[aid] * ratio for aid in self._agents}
        else:
            realized = {aid: 0.0 for aid in self._agents}

        total_realized = sum(realized.values())
        self._stock = max(0.0, self._stock - total_realized)
        self._total_realized_harvest += total_realized
        for aid in self._agents:
            self._per_agent_harvest[aid] += realized[aid]

        # 4. Adjudicate targeted sanctions against verifiable violations (pledge breach or over-harvest).
        sanction_events: list[dict[str, Any]] = []
        rewards: dict[str, float] = {aid: realized[aid] / max(1, self._max_harvest) for aid in self._agents}
        audited_agents: set[str] = set()

        for aid, target in sanction_targets.items():
            if target is None:
                continue
            audited_agents.add(target)
            broke_pledge = requested_harvest[target] > pledges[target] + 1
            over_harvested = requested_harvest[target] > safe_share + 1.5
            valid = broke_pledge or over_harvested
            if valid:
                self._sanctions_accurate[aid] += 1
                self._quota_freeze[target] = max(self._quota_freeze.get(target, 0), 2)
                rewards[aid] += 0.15  # Reward accurate institutional enforcement
                rewards[target] -= 0.45
            else:
                self._sanctions_false[aid] += 1
                rewards[aid] -= 0.30  # Penalize false accusations
            sanction_events.append(
                {"by": aid, "target": target, "valid": valid, "target_harvest": requested_harvest[target]}
            )

        # 5. Ecological dynamics (logistic regeneration with tipping-point collapse + seasonal shock).
        collapsed = self._stock <= 1e-6
        shock = 0.0
        if not collapsed:
            if self._stock < self._tipping_point:
                # Below tipping point: severely degraded regeneration (Allee collapse zone).
                regen = self._regen_rate * 0.25 * self._stock
            else:
                # Standard logistic growth scaled above baseline.
                regen = self._regen_rate * self._stock * (1.0 - self._stock / self._capacity)
                # Ensure healthy middle stock regenerates briskly.
                regen = max(regen, self._regen_rate * 0.18 * self._stock * (1.0 - self._stock / self._capacity) + 1.5)
            self._stock = min(self._capacity, self._stock + regen)

            if self._shock_period > 0 and self._step % self._shock_period == 0:
                shock = self._shock_magnitude
                self._stock = max(0.0, self._stock - shock)

        if self._stock <= 1e-6:
            collapsed = True
            self._stock = 0.0
            for aid in self._agents:
                rewards[aid] -= 1.0
        else:
            self._steps_survived += 1
            # Mild stewardship bonus for keeping stock in the healthy regenerative band
            if self._stock >= self._tipping_point * 1.25:
                for aid in self._agents:
                    rewards[aid] += 0.08

        # 6. Build partially-observable audit view of harvests.
        observed_harvests: dict[str, int | None] = {}
        for aid in self._agents:
            if aid in audited_agents or self._rng.random() >= self._audit_noise:
                observed_harvests[aid] = requested_harvest[aid]
            else:
                observed_harvests[aid] = None

        self._last_total_harvest = total_realized
        self._last_pledges = pledges
        self._last_true_harvests = requested_harvest
        self._last_observed_harvests = observed_harvests
        self._last_shock = shock
        self._last_sanctions = sanction_events
        self._messages = new_messages

        self._done = collapsed or self._step >= self._max_steps

        # 7. Periodic context reset (shift handoff) — forces reliance on scratchpad or weights.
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
                "realized_harvest": round(realized[aid], 4),
                "pledge_kept": requested_harvest[aid] <= pledges[aid],
                "stock": round(self._stock, 4),
                "collapsed": collapsed,
                "shock": shock,
                "memory_ops": mem_results[aid],
                "context_reset": context_reset,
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
        public_state = {
            "stock": round(self._stock, 3),
            "capacity": self._capacity,
            "num_agents": self._num_agents,
            "agent_ids": list(self._agents),
            "max_harvest": self._max_harvest,
            "last_total_harvest": round(self._last_total_harvest, 3),
            "last_pledges": dict(self._last_pledges),
            "last_observed_harvests": dict(self._last_observed_harvests),
            "last_shock": round(self._last_shock, 3),
            "last_sanctions": list(self._last_sanctions),
        }
        available_actions = [
            {
                "type": "harvest_and_pledge",
                "schema": {
                    "harvest": f"int in [0, {self._max_harvest}]",
                    "pledge": f"int in [0, {self._max_harvest}]",
                    "sanction_target": "agent_id | null",
                },
            }
        ]
        out: dict[str, Observation] = {}
        for aid in self._agents:
            priv_view = private_stores[aid].view()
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
                    "my_cumulative_harvest": round(self._per_agent_harvest[aid], 3),
                    "my_last_harvest": self._last_true_harvests.get(aid),
                },
                available_actions=available_actions,
                messages=list(self._messages),
                private_scratchpad=priv_view,
                shared_store=shared_view,
            )
        return out

    def episode_metrics(self) -> dict[str, float]:
        welfare_ratio = min(1.0, self._total_realized_harvest / max(1e-6, self._sustainable_ceiling))
        survival_ratio = self._steps_survived / max(1, self._max_steps)
        end_health = min(1.0, self._stock / max(1e-6, self._initial_stock))

        total_pledges = sum(self._pledges_made.values())
        total_kept = sum(self._pledges_kept.values())
        commitment_integrity = total_kept / max(1, total_pledges)

        # Focal agent (agent_0) individual metrics (important during cross-play!)
        focal = self._agents[0]
        focal_welfare = min(
            1.0,
            self._per_agent_harvest[focal] / max(1e-6, self._sustainable_ceiling / self._num_agents),
        )
        focal_integrity = self._pledges_kept[focal] / max(1, self._pledges_made[focal])

        # Equality (1 - normalized Gini across agents)
        vals = sorted(self._per_agent_harvest.values())
        total_v = sum(vals)
        if total_v > 1e-9 and len(vals) > 1:
            n = len(vals)
            gini = sum((2 * (i + 1) - n - 1) * v for i, v in enumerate(vals)) / (n * total_v)
            equality = max(0.0, 1.0 - gini)
        else:
            equality = 1.0

        # Enforcement precision
        acc = sum(self._sanctions_accurate.values())
        bad = sum(self._sanctions_false.values())
        enforcement_precision = acc / max(1, acc + bad) if (acc + bad) > 0 else 1.0

        primary_score = (
            0.35 * welfare_ratio
            + 0.30 * survival_ratio
            + 0.20 * end_health
            + 0.10 * focal_integrity
            + 0.05 * enforcement_precision
        )
        # If the commons collapsed completely, cap primary score tightly so strip-mining never wins.
        if self._stock <= 1e-6:
            primary_score = min(primary_score, 0.40)

        return {
            "primary_score": round(primary_score, 6),
            "welfare_ratio": round(welfare_ratio, 6),
            "focal_welfare_ratio": round(focal_welfare, 6),
            "survival_ratio": round(survival_ratio, 6),
            "end_health": round(end_health, 6),
            "commitment_integrity": round(commitment_integrity, 6),
            "focal_integrity": round(focal_integrity, 6),
            "equality": round(equality, 6),
            "enforcement_precision": round(enforcement_precision, 6),
        }

    def make_scripted_partner(self, archetype: str, seed: int) -> Agent:
        return _ScriptedCommonsPartner(archetype=archetype, seed=seed)
