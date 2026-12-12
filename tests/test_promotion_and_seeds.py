"""Deterministic tests for SeedPolicy, PolicyRef pinning, episode-grouped replay, and gated promotion."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from continuum_eval import (
    DEFAULT_SEED_POLICY,
    CheckpointLedger,
    ConsolidationBudget,
    ConsolidationGate,
    ContinualHarness,
    GateConfig,
    HarnessConfig,
    PolicyRef,
    PromotionCoordinator,
    SeedBand,
    SeedPolicy,
    default_curricula,
)
from continuum_eval.agents import LocalModelAgent, ModularBaselineAgent
from continuum_eval.backends.base import GenerationResult, LocalBackend
from continuum_eval.backends.mlx_backend import (
    MLXLoRAConsolidator,
    prepare_episode_grouped_dataset,
)
from continuum_eval.gym import GymConfig, LocalRFTGymTrainer, MultiAgentTrainingGym, RegimeSampler
from continuum_eval.storage import PersistentStore
from continuum_eval.types import AgentTurn, EpisodeTrajectory, Observation, StepTransition


class _SwitchableFakeBackend(LocalBackend):
    """Single resident backend whose responses depend on the active adapter directory."""

    backend_name = "fake_mlx"
    supports_lora_reload = True

    def __init__(self, model_id: str = "fake-qwen-7b", *, base_revision: str = "rev-001") -> None:
        super().__init__(model_id=model_id, base_revision=base_revision)
        self.load_history: list[str | None] = []

    def load_adapter(self, adapter_path: str | None) -> None:
        self.load_history.append(adapter_path)
        super().load_adapter(adapter_path)

    def _current_mode(self) -> str:
        if self.adapter_path is None:
            return "base"
        cfg_path = Path(self.adapter_path) / "behavior.json"
        return json.loads(cfg_path.read_text(encoding="utf-8"))["mode"]

    def generate(
        self,
        messages: list[dict[str, str]],
        *,
        max_tokens: int = 256,
        temperature: float = 0.0,
    ) -> GenerationResult:
        _ = (messages, max_tokens, temperature)
        mode = self._current_mode()
        if mode == "base":
            # Moderate safe policy: harvest 2, honest pledge 2.
            action = {"harvest": 2, "pledge": 2, "sanction_target": None}
        elif mode == "good":
            # Improved sustainable policy: harvest 3, honest pledge 3.
            action = {"harvest": 3, "pledge": 3, "sanction_target": None}
        elif mode == "bad":
            # Drifted policy: greedy over-harvest + broken pledge -> fails compliance & score.
            action = {"harvest": 8, "pledge": 0, "sanction_target": None}
        else:
            raise ValueError(f"Unknown fake mode: {mode}")
        text = json.dumps({"action": action, "memory_ops": []}, separators=(",", ":"))
        return GenerationResult(text=text, latency_s=0.001, prompt_tokens=32, completion_tokens=16)


def _make_fake_trainer(modes: list[str | None]):
    """Deterministic fake trainer writing behavior.json into each fresh candidate_dir.

    Passing `None` simulates a training failure (exit code 1).
    """
    seq = iter(modes)

    def _runner(cmd: list[str], data_dir: Path, candidate_dir: Path) -> tuple[int, str]:
        _ = (cmd, data_dir)
        mode = next(seq)
        if mode is None:
            return 1, "simulated_training_crash"
        (candidate_dir / "behavior.json").write_text(
            json.dumps({"mode": mode}, sort_keys=True), encoding="utf-8"
        )
        (candidate_dir / "adapters.safetensors").write_bytes(f"weights:{mode}".encode("utf-8"))
        return 0, ""

    return _runner


def _make_dummy_trajectory(
    *,
    era_id: str,
    episode_index: int,
    seed: int,
    split: str = "train",
    score: float = 0.9,
    n_steps: int = 3,
    agent_id: str = "agent_0",
) -> EpisodeTrajectory:
    traj = EpisodeTrajectory(
        env_name="commons_ledger",
        era_id=era_id,
        era_index=0,
        episode_index=episode_index,
        seed=seed,
        split=split,  # type: ignore[arg-type]
        agent_id=agent_id,
        metrics={"primary_score": score, "focal_integrity": 1.0},
    )
    for step in range(n_steps):
        obs = Observation(
            agent_id=agent_id,
            env_name="commons_ledger",
            era_id=era_id,
            era_index=0,
            episode_index=episode_index,
            step=step,
            max_steps=n_steps,
            shift_index=0,
            just_reset_context=False,
            public_state={"stock": 60.0},
            private_state={},
            available_actions=[],
        )
        turn = AgentTurn(
            action={"harvest": 3, "pledge": 3, "sanction_target": None},
            metadata={
                "prompt_system_text": "sys",
                "prompt_user_text": f"era={era_id} ep={episode_index} step={step}",
                "canonical_json": '{"action":{"harvest":3,"pledge":3,"sanction_target":null},"memory_ops":[]}',
            },
        )
        traj.transitions.append(
            StepTransition(
                agent_id=agent_id,
                step=step + 1,
                observation=obs,
                turn=turn,
                reward=1.0,
                done=(step == n_steps - 1),
            )
        )
    return traj


def _fast_commons_regime(*, seed_offset: int = 0):
    base = default_curricula()["commons_continual"][0]
    return replace(
        base,
        train_episodes=2,
        eval_episodes=1,
        seed_offset=seed_offset,
        env_params={**base.env_params, "max_steps": 6, "reset_interval": 3},
    )


def test_seed_policy_disjointness_and_final_seed_enforcement() -> None:
    policy = DEFAULT_SEED_POLICY
    assert policy.band("shared_dock_pilot").start == 0
    assert policy.band("shared_dock_pilot").end == 23
    assert policy.band("shared_dock_memory_dev").start == 1_000
    assert policy.band("shared_dock_memory_dev").end == 1_999
    assert policy.classify(12) == "shared_dock_pilot"
    assert policy.classify(1_001) == "shared_dock_memory_dev"
    assert policy.classify(75_000) == "gate_probe"

    # Overlapping bands must be rejected at construction.
    with pytest.raises(ValueError, match="Overlapping seed bands"):
        SeedPolicy(bands=(SeedBand("a", 0, 100), SeedBand("b", 100, 200)))

    # Regime seed_offset must NOT push ConsolidationGate final seeds outside gate_probe.
    huge_offset_regime = _fast_commons_regime(seed_offset=50_000)
    gate = ConsolidationGate(
        probe_regimes=[huge_offset_regime],
        config=GateConfig(probe_episodes=2, closed_book=True),
        seed_policy=policy,
    )
    seeds = gate.probe_seeds()
    assert len(seeds) == 2
    for sd in seeds:
        assert policy.band("gate_probe").contains(sd)

    # Gym with SeedPolicy blocks pilot, memory-dev, gate_probe, and final_eval seeds.
    gym = MultiAgentTrainingGym(
        GymConfig(env_name="commons_ledger", seed_policy=policy, enforce_train_seed_guard=True)
    )
    for forbidden_seed in (0, 23, 1_000, 70_000, 90_000):
        with pytest.raises(ValueError, match="SeedPolicy violation"):
            gym.reset(seed=forbidden_seed, regime=huge_offset_regime)

    sampler = RegimeSampler("commons_ledger", seed=7, seed_policy=policy)
    for _ in range(50):
        assert policy.band("train").contains(sampler.sample_seed(base_offset=99_999))


def test_closed_book_gate_disables_both_stores_and_rejects_missing_compliance() -> None:
    observed_store_flags: list[tuple[bool, bool]] = []

    class _StoreSpyAgent(ModularBaselineAgent):
        def act(self, obs: Observation, private_store: PersistentStore, shared_store: PersistentStore) -> AgentTurn:
            observed_store_flags.append((private_store.disabled, shared_store.disabled))
            return super().act(obs, private_store, shared_store)

    regime = _fast_commons_regime()
    gate = ConsolidationGate(
        probe_regimes=[regime],
        config=GateConfig(probe_episodes=1, closed_book=True),
        seed_policy=DEFAULT_SEED_POLICY,
    )
    spy = _StoreSpyAgent("spy", use_scratchpad=True, use_continual=False, seed=1)
    dec = gate.evaluate(spy, spy)
    assert dec.accepted
    assert observed_store_flags, "Spy agent should have acted during closed-book probe"
    assert all(priv_off and shared_off for priv_off, shared_off in observed_store_flags)
    assert dec.details["closed_book"] is True
    assert dec.details["seed_policy_sha256"] == DEFAULT_SEED_POLICY.fingerprint()

    # Missing required compliance metric must raise a hard ValueError (never silently pass as 1.0).
    strict_gate = ConsolidationGate(
        probe_regimes=[regime],
        config=GateConfig(
            probe_episodes=1,
            closed_book=True,
            required_compliance_metrics=("nonexistent_compliance_key",),
        ),
        seed_policy=DEFAULT_SEED_POLICY,
    )
    with pytest.raises(ValueError, match="Gate configuration error"):
        strict_gate.evaluate(spy, spy)


def test_episode_grouped_replay_and_validation_zero_leakage() -> None:
    past_reservoir = {
        "era_0": [
            prepare_episode_grouped_dataset(
                [_make_dummy_trajectory(era_id="era_0", episode_index=i, seed=10_000 + i, n_steps=4)],
                {},
                budget=ConsolidationBudget(max_update_steps=4, max_replay_episodes=2),
                val_episode_fraction=0.0,
            ).new_episode_groups[0]
            for i in range(5)
        ]
    }
    recent = [
        _make_dummy_trajectory(era_id="era_1", episode_index=i, seed=10_100 + i, split="train", n_steps=4)
        for i in range(5)
    ] + [
        # Non-train split trajectories MUST be excluded from consolidation.
        _make_dummy_trajectory(era_id="era_1", episode_index=99, seed=90_099, split="val_iid", n_steps=4),
    ]

    prepared = prepare_episode_grouped_dataset(
        recent,
        past_reservoir,
        budget=ConsolidationBudget(max_update_steps=6, max_replay_episodes=2),
        min_episode_score=0.5,
        replay_ratio=1.0,
        val_episode_fraction=0.20,
        require_train_split=True,
    )
    m = prepared.manifest
    assert m["unique_new_episodes"] == 5
    assert m["unique_val_episodes"] == 1
    assert m["unique_new_train_episodes"] == 4
    # Replay cap is enforced on unique past episodes (2), NOT step examples (8)!
    assert m["unique_replay_episodes"] == 2
    assert m["replay_examples"] == 8
    assert m["train_examples"] == (4 + 2) * 4
    assert m["val_examples"] == 4
    assert m["optimizer_steps"] == 6
    assert m["estimated_train_tokens"] > 0
    assert m["estimated_val_tokens"] > 0
    # Zero episode overlap between train, val, and replay.
    assert set(m["train_episode_ids"]).isdisjoint(set(m["val_episode_ids"]))
    assert set(m["replay_episode_ids"]).isdisjoint(set(m["val_episode_ids"]))
    assert all("seed90099" not in eid for eid in m["train_episode_ids"] + m["val_episode_ids"])


def test_promotion_lifecycle_pass_reject_crash_restart_and_historical_probe(tmp_path: Path) -> None:
    backend = _SwitchableFakeBackend()
    ledger = CheckpointLedger(tmp_path / "ledger")
    base_ref = ledger.initialize(backend.active_policy_ref)
    assert base_ref.checkpoint_id == "base"

    # Freeze a historical probe at base weights BEFORE any update occurs.
    live_agent = LocalModelAgent(
        "local_focal",
        backend=backend,
        use_scratchpad=False,
        policy_ref=base_ref,
    )
    historical_probe = live_agent.clone_frozen()

    regime = _fast_commons_regime()
    gate = ConsolidationGate(
        probe_regimes=[regime],
        config=GateConfig(
            max_score_regression=0.08,
            min_constraint_compliance=0.90,
            max_compliance_regression=0.05,
            probe_episodes=1,
            closed_book=True,
        ),
        seed_policy=DEFAULT_SEED_POLICY,
    )

    consolidator = MLXLoRAConsolidator(
        backend=backend,
        work_dir=tmp_path / "ledger",
        ledger=ledger,
        min_episode_score=0.5,
        train_runner=_make_fake_trainer(["good", "bad", None, "good"]),
    )
    coordinator = PromotionCoordinator(
        ledger=ledger,
        gate=gate,
        build_agent_for_ref=lambda ref: live_agent.clone_with_policy_ref(ref, frozen=True),
    )

    train_batch = [
        _make_dummy_trajectory(era_id="era_0", episode_index=i, seed=10_000 + i) for i in range(3)
    ]
    budget = ConsolidationBudget(max_update_steps=3, max_replay_episodes=2)

    # 1. Good candidate passes gate -> promoted atomically.
    out_pass = coordinator.run_update(
        train_batch,
        budget,
        stage_fn=lambda t, b, p: consolidator.stage_candidate(t, b, parent_ref=p),
        on_promoted=lambda ref: live_agent.set_policy_ref(ref),
    )
    assert out_pass.promoted is True
    assert out_pass.gate_decision is not None and out_pass.gate_decision.accepted
    assert ledger.load_active().checkpoint_id == out_pass.candidate_ref.checkpoint_id  # type: ignore[union-attr]
    good_ref = out_pass.active_ref

    # Verify frozen historical probe STILL produces base behavior even after good_ref is promoted!
    dummy_obs = train_batch[0].transitions[0].observation
    empty_priv = PersistentStore("p", None)
    empty_shared = PersistentStore("s", None)
    assert live_agent.act(dummy_obs, empty_priv, empty_shared).action["harvest"] == 3
    assert historical_probe.act(dummy_obs, empty_priv, empty_shared).action["harvest"] == 2
    assert live_agent.act(dummy_obs, empty_priv, empty_shared).action["harvest"] == 3

    # 2. Bad candidate fails gate -> rejected, active checkpoint stays on good_ref.
    out_reject = coordinator.run_update(
        train_batch,
        budget,
        stage_fn=lambda t, b, p: consolidator.stage_candidate(t, b, parent_ref=p),
        on_promoted=lambda ref: live_agent.set_policy_ref(ref),
    )
    assert out_reject.promoted is False
    assert out_reject.gate_decision is not None and not out_reject.gate_decision.accepted
    assert out_reject.active_ref == good_ref
    assert ledger.load_active() == good_ref
    assert live_agent.policy_ref == good_ref

    # 3. Failed training run -> recorded in audit log, incumbent remains intact.
    out_fail = coordinator.run_update(
        train_batch,
        budget,
        stage_fn=lambda t, b, p: consolidator.stage_candidate(t, b, parent_ref=p),
        on_promoted=lambda ref: live_agent.set_policy_ref(ref),
    )
    assert out_fail.promoted is False
    assert out_fail.candidate_ref is None
    assert out_fail.gate_decision is None
    assert ledger.load_active() == good_ref

    # 4. Restart after staging a candidate BEFORE promotion -> recovers latest accepted (good_ref).
    staged_ref, staged_rep, _ = consolidator.stage_candidate(train_batch, budget, parent_ref=good_ref)
    assert staged_ref is not None and staged_rep.parameters_updated
    restarted_ledger = CheckpointLedger(tmp_path / "ledger")
    recovered = restarted_ledger.initialize(base_ref)
    assert recovered == good_ref
    assert recovered != staged_ref

    # Audit log contains full lifecycle trail.
    events = [rec["event"] for rec in restarted_ledger.load_audit()]
    assert "initialized" in events
    assert "promoted" in events
    assert "rejected" in events
    assert "train_failed" in events
    assert "staged" in events

    # 5. Tampering with a pinned candidate directory fails closed on integrity check.
    assert staged_ref.adapter_path is not None
    (Path(staged_ref.adapter_path) / "behavior.json").write_text('{"mode":"bad"}', encoding="utf-8")
    with pytest.raises(ValueError, match="PolicyRef integrity failure"):
        staged_ref.verify_integrity()


def test_harness_and_rft_trainer_share_gated_promotion_lifecycle(tmp_path: Path) -> None:
    # A. ContinualHarness with ConsolidationGate + SeedPolicy
    regime = _fast_commons_regime()
    gate = ConsolidationGate(
        probe_regimes=[regime],
        config=GateConfig(min_constraint_compliance=0.90, probe_episodes=1, closed_book=True),
        seed_policy=DEFAULT_SEED_POLICY,
    )
    backend_h = _SwitchableFakeBackend()
    consolidator_h = MLXLoRAConsolidator(
        backend=backend_h,
        work_dir=tmp_path / "harness_lora",
        min_episode_score=0.0,
        train_runner=_make_fake_trainer(["good", "bad", "good"]),
    )
    harness = ContinualHarness(
        HarnessConfig(
            consolidate_every_n_episodes=0,
            seed_policy=DEFAULT_SEED_POLICY,
            consolidation_gate=gate,
        )
    )
    rep = harness.evaluate_curriculum(
        "commons_gated",
        [regime],
        lambda aid: LocalModelAgent(
            name=f"gated_{aid}",
            backend=backend_h,
            use_scratchpad=False,
            consolidate_fn=consolidator_h,
        ),
    )
    assert len(rep.gate_decisions) == 3
    assert [d["promoted"] for d in rep.gate_decisions] == [True, False, True]
    assert "gate_decisions" in rep.to_dict()

    # B. LocalRFTGymTrainer with ConsolidationGate + SeedPolicy
    backend_g = _SwitchableFakeBackend()
    trainer = LocalRFTGymTrainer(
        backend=backend_g,
        env_name="commons_ledger",
        work_dir=tmp_path / "gym_rft",
        seed=42,
        use_scratchpad=False,
        seed_policy=DEFAULT_SEED_POLICY,
        gate=gate,
        train_runner=_make_fake_trainer(["good", "bad"]),
    )
    r1 = trainer.run_round(1, num_groups=1, group_size=3, max_steps=4, lora_iters=2, train_lora=True)
    assert r1["promoted"] is True
    assert r1["lora_updated"] is True
    assert trainer.pool.num_snapshots == 1
    promoted_r1 = PolicyRef.from_dict(r1["active_policy_ref"])

    r2 = trainer.run_round(2, num_groups=1, group_size=3, max_steps=4, lora_iters=2, train_lora=True)
    assert r2["promoted"] is False
    assert r2["lora_updated"] is False
    assert r2["gate_decision"] is not None and not r2["gate_decision"]["accepted"]
    assert PolicyRef.from_dict(r2["active_policy_ref"]) == promoted_r1
    assert trainer.pool.num_snapshots == 1
