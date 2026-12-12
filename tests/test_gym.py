"""Tests for MultiAgentTrainingGym, train-seed guard, PartnerPool, GRPOBatcher, and CPU hillclimber."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from continuum_eval.agents import LLMAgentAdapter, ModularBaselineAgent
from continuum_eval.envs import default_curricula
from continuum_eval.envs.shared_dock import SharedDockPartner
from continuum_eval.gym import (
    EvolutionaryGymTrainer,
    GRPOBatcher,
    GymConfig,
    MultiAgentTrainingGym,
    ParametricCommonsPolicy,
    PartnerPool,
    PartnerPoolConfig,
    PartnerSpec,
)
from continuum_eval.types import AgentTurn, MemoryOp, RegimeSpec, StorageBudget
from flock_flow.agents import scripted_agent


def test_train_seed_guard_blocks_eval_band() -> None:
    gym = MultiAgentTrainingGym(GymConfig(env_name="commons_ledger", enforce_train_seed_guard=True))
    eval_regime = default_curricula()["commons_continual"][0]
    with pytest.raises(ValueError, match="Train seed guard violation"):
        gym.reset(seed=eval_regime.seed_offset + 50_000, regime=eval_regime)


def test_focal_step_partner_pool_and_hygiene_shaping() -> None:
    pool = PartnerPool(
        "commons_ledger",
        config=PartnerPoolConfig(self_play_prob=0.0, historical_prob=0.0, scripted_prob=1.0),
        seed=5,
    )
    gym = MultiAgentTrainingGym(
        GymConfig(
            env_name="commons_ledger",
            private_budget=StorageBudget(max_bytes=16, eviction_policy="reject", persistence_scope="episode"),
            hygiene_penalty_weight=0.1,
            seed=5,
        ),
        partner_pool=pool,
    )
    focal = ModularBaselineAgent("focal", use_scratchpad=True, use_continual=False, seed=5)
    obs_dict = gym.reset(focal_agent=focal)
    assert "agent_0" in obs_dict
    assert all(v.startswith("scripted:") for v in gym.partner_labels.values())

    # Oversize memory write triggers hygiene shaping penalty
    bad_turn = AgentTurn(
        action={"harvest": 2, "pledge": 2, "sanction_target": None},
        memory_ops=[MemoryOp("private", "write", "huge", "x" * 100)],
    )
    _, reward, _, _, _ = gym.step_focal(bad_turn)
    assert gym.private_stores["agent_0"].telemetry.rejected_writes == 1
    assert isinstance(reward, float)


def test_grpo_batcher_advantages_and_jsonl_export(tmp_path: Path) -> None:
    gym = MultiAgentTrainingGym(GymConfig(env_name="guild_relay", difficulty=0.4, seed=12))
    batcher = GRPOBatcher(gym)
    agent = ModularBaselineAgent("scratch", use_scratchpad=True, use_continual=False, seed=12)

    grp = batcher.collect_group(agent, group_size=4)
    assert len(grp.rollouts) == 4
    # Group advantages sum to ~0
    assert abs(sum(r.advantage for r in grp.rollouts)) < 1e-4

    out_file = tmp_path / "grpo.jsonl"
    n = batcher.export_grpo_jsonl([grp], out_file)
    assert n == 4
    lines = out_file.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 4
    rec = json.loads(lines[0])
    assert {"advantage", "outcome_score", "group_seed", "partner_labels", "steps"} <= set(rec.keys())


def test_evolutionary_gym_trainer_hillclimbs_heldout_eval() -> None:
    trainer = EvolutionaryGymTrainer(seed=42, population_size=8, episodes_per_cand=3)
    trained_policy, logs = trainer.train(rounds=5, initial_policy=ParametricCommonsPolicy())

    start_score = logs[0].heldout_hillclimb_score
    end_score = logs[-1].heldout_hillclimb_score
    assert end_score > start_score + 0.10
    assert logs[-1].partner_pool_snapshots == 5
    # Verify learned policy moved away from greedy/low-buffer init toward stewardship
    assert trained_policy.params["harvest_scale"] < 0.50


def test_registered_partner_draws_are_role_scoped_and_independent_of_order() -> None:
    members = [
        PartnerSpec("dock-v1", lambda _: SharedDockPartner("dock"), roles=frozenset({"dock"})),
        PartnerSpec("depot-v1", lambda _: SharedDockPartner("depot"), roles=frozenset({"A", "B"})),
        PartnerSpec("depot-v2", lambda _: SharedDockPartner("depot-v2"), roles=frozenset({"A", "B"}), weight=2.0),
    ]
    pool = PartnerPool("shared_dock", seed=42, members=members)
    reordered = PartnerPool("shared_dock", seed=42, members=reversed(members))
    roles = {"agent_0": "dock", "agent_1": "A", "agent_2": "B"}
    roster = pool.resolve_roster(roles, 10_008)
    assert roster["agent_0"].policy_id == "dock-v1"
    pool.resolve_roster(roles, 10_009)
    assert reordered.resolve_roster(dict(reversed(roles.items())), 10_008) == roster
    assert pool.resolve_roster({"agent_2": "B"}, 10_008)["agent_2"] == roster["agent_2"]
    fixed = pool.resolve_roster(roles, 10_008, fixed={"agent_1": "depot-v2", "agent_2": "depot-v2"})
    assert fixed["agent_1"].policy_id == fixed["agent_2"].policy_id == "depot-v2"
    assert fixed["agent_1"].seed == roster["agent_1"].seed
    partners = pool.open_roster(fixed)
    assert partners["agent_1"] is not partners["agent_2"]
    assert all(agent.frozen for agent in partners.values())
    with pytest.raises(ValueError, match="not registered for agent_0"):
        pool.resolve_roster(roles, 10_008, fixed={"agent_0": "depot-v1"})


def test_mixed_dock_rollouts_export_roster_and_skip_inactive_model_turns(tmp_path: Path) -> None:
    model_rounds = []

    def complete(messages, _tools):
        observation = json.loads(messages[-1]["content"])
        request = observation["private_state"]
        model_rounds.append((request["role"], request["round"], len(messages)))
        reply = scripted_agent({**request, "messages": observation["messages"]})
        if request["phase"] == "message":
            return {"action": {}, "message": reply.action}
        return {"action": reply.action}

    pool = PartnerPool("shared_dock", members=[
        PartnerSpec("dock-script-v1", lambda _: SharedDockPartner("dock"), roles=frozenset({"dock"})),
        PartnerSpec("depot-adapter-v1", lambda _: LLMAgentAdapter("depot", complete), roles=frozenset({"B"})),
    ])
    gym = MultiAgentTrainingGym(GymConfig(env_name="shared_dock"), partner_pool=pool)
    batcher = GRPOBatcher(gym)
    focal = LLMAgentAdapter("focal", complete)
    regime = RegimeSpec("handoff", "shared_dock", "Alternating active roles", {
        "protocol": "handoff", "reset_on_closure": True,
    })
    group = batcher.collect_group(
        focal, seed=0, regime=regime, group_size=2, focal_id="agent_1",
        fixed_partners={"agent_0": "dock-script-v1"},
    )
    assert model_rounds == [("A", 1, 2), ("B", 1, 2), ("A", 3, 2), ("B", 3, 2)] * 2
    first, second = group.rollouts
    assert first.partner_assignments == second.partner_assignments
    assert first.partner_assignments["agent_2"].role == "B"
    assert first.trajectory.transitions[0].info["context_reset"] is True
    assert first.trajectory.transitions[1].observation.available_actions == []
    out = tmp_path / "mixed-rollouts.jsonl"
    batcher.export_grpo_jsonl([group], out)
    records = [json.loads(line) for line in out.read_text().splitlines()]
    assert records[0]["partner_assignments"] == records[1]["partner_assignments"]
    assert records[0]["partner_assignments"]["agent_2"] == {
        "role": "B", "policy_id": "depot-adapter-v1", "seed": first.partner_assignments["agent_2"].seed,
    }


def test_registered_partner_replacement_starts_with_a_fresh_private_store() -> None:
    pool = PartnerPool("shared_dock", members=[
        PartnerSpec(name, lambda _: SharedDockPartner("dispatcher"), roles=frozenset({"A", "B"}))
        for name in ("first-v1", "second-v1")
    ])
    gym = MultiAgentTrainingGym(GymConfig(
        env_name="shared_dock", private_budget=StorageBudget(persistence_scope="lifetime"),
    ), partner_pool=pool)
    regime = RegimeSpec("memory", "shared_dock", "Shift reset", {"reset_on_closure": True})
    focal = SharedDockPartner("dock")
    gym.reset(seed=0, regime=regime, focal_agent=focal, fixed_partners={"agent_1": "first-v1"})
    old_store = gym.private_stores["agent_1"]
    old_store.apply(MemoryOp("private", "write", "old", "first policy's note"), author="agent_1")
    old_pointer = old_store.get_entry("old").event_id
    observations = gym.reset(seed=0, regime=regime, focal_agent=focal, fixed_partners={"agent_1": "second-v1"})
    assert gym.private_stores["agent_1"].get_event(old_pointer) is None
    assert observations["agent_1"].private_scratchpad["entries"] == {}
