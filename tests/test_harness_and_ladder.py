"""Integration tests for leak-free continual eval, LLM adapter, RLVR export, and hillclimb ladder."""

import json
from pathlib import Path

from continuum_eval.agents import LLMAgentAdapter, ModularBaselineAgent, RandomAgent
from continuum_eval.envs import default_curricula
from continuum_eval.harness import ContinualHarness, HarnessConfig
from continuum_eval.types import ConsolidationReport, StorageBudget


def test_guild_hillclimb_ladder_and_catastrophic_forgetting() -> None:
    regimes = default_curricula()["guild_continual"]
    cfg = HarnessConfig(
        private_budget=StorageBudget(max_bytes=2048, max_entries=24, persistence_scope="episode"),
        shared_budget=StorageBudget(max_bytes=3072, max_entries=32, persistence_scope="episode"),
        base_seed=42,
    )
    harness = ContinualHarness(cfg)

    r_random = harness.evaluate_curriculum("guild_continual", regimes, lambda aid: RandomAgent(seed=42))
    r_stateless = harness.evaluate_curriculum(
        "guild_continual",
        regimes,
        lambda aid: ModularBaselineAgent("stateless", use_scratchpad=False, use_continual=False, seed=42),
    )
    r_scratch = harness.evaluate_curriculum(
        "guild_continual",
        regimes,
        lambda aid: ModularBaselineAgent("scratchpad", use_scratchpad=True, use_continual=False, seed=42),
    )
    r_noreplay = harness.evaluate_curriculum(
        "guild_continual",
        regimes,
        lambda aid: ModularBaselineAgent(
            "hybrid_noreplay", use_scratchpad=True, use_continual=True, use_replay=False, seed=42
        ),
    )
    r_hybrid = harness.evaluate_curriculum(
        "guild_continual",
        regimes,
        lambda aid: ModularBaselineAgent(
            "hybrid_replay", use_scratchpad=True, use_continual=True, use_replay=True, seed=42
        ),
    )

    assert r_hybrid.summary["hillclimb_score"] > r_scratch.summary["hillclimb_score"]
    assert r_scratch.summary["hillclimb_score"] > r_stateless.summary["hillclimb_score"]
    assert r_stateless.summary["hillclimb_score"] > r_random.summary["hillclimb_score"]
    # Without replay, continual learning suffers severe measurable forgetting (negative BWT)
    assert r_noreplay.summary["backward_transfer"] < -0.25
    assert r_hybrid.summary["backward_transfer"] >= -0.05


def test_commons_continual_improvement_and_rlvr_export(tmp_path: Path) -> None:
    regimes = default_curricula()["commons_continual"]
    rlvr_file = tmp_path / "trajs.jsonl"
    cfg = HarnessConfig(
        private_budget=StorageBudget(max_bytes=2048, max_entries=24, persistence_scope="episode"),
        shared_budget=StorageBudget(max_bytes=3072, max_entries=32, persistence_scope="episode"),
        base_seed=7,
        export_rlvr_path=str(rlvr_file),
    )
    harness = ContinualHarness(cfg)

    r_stateless = harness.evaluate_curriculum(
        "commons_continual",
        regimes,
        lambda aid: ModularBaselineAgent("stateless", use_scratchpad=False, use_continual=False, seed=7),
    )
    r_hybrid = harness.evaluate_curriculum(
        "commons_continual",
        regimes,
        lambda aid: ModularBaselineAgent(
            "hybrid_replay", use_scratchpad=True, use_continual=True, use_replay=True, seed=7
        ),
    )
    assert r_hybrid.summary["hillclimb_score"] > r_stateless.summary["hillclimb_score"]
    assert r_hybrid.consolidation_steps_total > 0

    lines = rlvr_file.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) > 0
    first = json.loads(lines[0])
    assert {"env_name", "era_id", "seed", "total_reward", "metrics", "steps"} <= set(first.keys())


def test_llm_adapter_context_reset_and_consolidation_hook() -> None:
    regimes = [default_curricula()["commons_continual"][0]]
    consolidate_calls = {"count": 0}
    max_history_seen = {"n": 0}

    def mock_complete(messages, tools):
        assert len(tools) == 2
        max_history_seen["n"] = max(max_history_seen["n"], len(messages))
        return {
            "action": {"harvest": 3, "pledge": 3, "sanction_target": None},
            "memory_ops": [
                {"target": "private", "op": "write", "key": "note", "value": "steady", "pinned": True}
            ],
            "message": None,
        }

    def mock_consolidate(trajs, budget):
        consolidate_calls["count"] += 1
        return ConsolidationReport(
            update_steps_used=min(2, budget.max_update_steps),
            replay_episodes_used=len(trajs),
            parameters_updated=True,
        )

    cfg = HarnessConfig(base_seed=3, consolidate_every_n_episodes=5)
    harness = ContinualHarness(cfg)
    rep = harness.evaluate_curriculum(
        "commons_single",
        regimes,
        lambda aid: LLMAgentAdapter(
            name="mock_llm",
            complete_fn=mock_complete,
            consolidate_fn=mock_consolidate,
        ),
    )
    assert consolidate_calls["count"] > 0
    assert rep.consolidation_steps_total > 0
    assert rep.storage_summary["peak_private_bytes"] > 0
    # Context reset every 6 steps guarantees history never grows to full 24-step episode length (49+ msgs)
    assert max_history_seen["n"] < 20


def test_static_probe_dedup_matches_full_evaluation_exactly() -> None:
    regimes = default_curricula()["guild_continual"][:2]
    cfg_fast = HarnessConfig(
        private_budget=StorageBudget(persistence_scope="episode"),
        shared_budget=StorageBudget(persistence_scope="episode"),
        base_seed=42,
        skip_redundant_static_probes=True,
    )
    cfg_full = HarnessConfig(
        private_budget=StorageBudget(persistence_scope="episode"),
        shared_budget=StorageBudget(persistence_scope="episode"),
        base_seed=42,
        skip_redundant_static_probes=False,
    )
    r_fast = ContinualHarness(cfg_fast).evaluate_curriculum(
        "guild_continual",
        regimes,
        lambda aid: ModularBaselineAgent("scratchpad", use_scratchpad=True, use_continual=False, seed=42),
    )
    r_full = ContinualHarness(cfg_full).evaluate_curriculum(
        "guild_continual",
        regimes,
        lambda aid: ModularBaselineAgent("scratchpad", use_scratchpad=True, use_continual=False, seed=42),
    )
    assert r_fast.eval_matrix == r_full.eval_matrix
    assert r_fast.cross_play_scores == r_full.cross_play_scores
    assert r_fast.summary["hillclimb_score"] == r_full.summary["hillclimb_score"]
