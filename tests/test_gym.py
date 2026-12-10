"""Tests for MultiAgentTrainingGym, train-seed guard, PartnerPool, GRPOBatcher, and CPU hillclimber."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from continuum_eval.agents import ModularBaselineAgent
from continuum_eval.envs import default_curricula
from continuum_eval.gym import (
    EvolutionaryGymTrainer,
    GRPOBatcher,
    GymConfig,
    MultiAgentTrainingGym,
    ParametricCommonsPolicy,
    PartnerPool,
    PartnerPoolConfig,
)
from continuum_eval.types import AgentTurn, MemoryOp, StorageBudget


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
