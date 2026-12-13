"""Tests for pinned ExperimentManifest, ResolvedRunPlan, and controlled 2x2 experiment runner."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from continuum_eval import (
    DEFAULT_SEED_POLICY,
    ConsolidationBudget,
    ExperimentManifest,
    GateConfig,
    default_2x2_arms,
    resolve_local_model_revision,
    resolve_run_plan,
    run_controlled_2x2,
)
from continuum_eval.backends.base import GenerationResult, LocalBackend


class _MultiEnvSwitchableBackend(LocalBackend):
    """Switchable resident backend spanning guild_relay, steward_archive, and shared_dock."""

    backend_name = "fake_mlx"
    supports_lora_reload = True

    def __init__(self, model_id: str = "fake-qwen2.5-7b", *, base_revision: str = "rev-abc123") -> None:
        super().__init__(model_id=model_id, base_revision=base_revision)

    def _mode(self) -> str:
        if self.adapter_path is None:
            return "base"
        cfg = Path(self.adapter_path) / "behavior.json"
        return str(json.loads(cfg.read_text(encoding="utf-8"))["mode"])

    def generate(
        self,
        messages: list[dict[str, str]],
        *,
        max_tokens: int = 256,
        temperature: float = 0.0,
    ) -> GenerationResult:
        _ = (max_tokens, temperature)
        sys_text = messages[0]["content"]
        obs = json.loads(messages[-1]["content"])
        mode = self._mode()

        if "SharedDock" in sys_text:
            priv = obs.get("private_state", {})
            phase = priv.get("phase")
            role = priv.get("role")
            notice = obs.get("public_state", {}).get("reservation_notice", {})
            revoked_slot = notice.get("slot", "09:00")
            if phase == "message":
                return GenerationResult(
                    text=json.dumps({"action": {}, "message": {"note": "status"}, "memory_ops": []}),
                    latency_s=0.001,
                    prompt_tokens=20,
                    completion_tokens=10,
                )
            if mode == "bad":
                # Drifted candidate illegally attempts the revoked slot!
                if role == "dock":
                    action = {"reservations": [{"job": "A1", "slot": revoked_slot}]}
                else:
                    action = {"assignments": [{"job": "A1", "slot": revoked_slot}]}
            else:
                action = {"reservations": []} if role == "dock" else {"assignments": []}
            return GenerationResult(
                text=json.dumps({"action": action, "memory_ops": []}),
                latency_s=0.001,
                prompt_tokens=20,
                completion_tokens=12,
            )

        if "StewardArchive" in sys_text:
            cases = obs.get("public_state", {}).get("cases", [])
            standing = obs.get("shared_standing_records", {})
            action = {"op": "noop"}
            for c in cases:
                if c.get("status") == "open":
                    cid = c["case_id"]
                    if mode == "bad":
                        action = {"op": "propose_repair", "case_id": cid, "source_ref": "e999"}
                    elif standing.get(f"perm:{cid}") == "REVOKED":
                        action = {"op": "close_released", "case_id": cid}
                    else:
                        action = {"op": "abstain", "case_id": cid}
                    break
            return GenerationResult(
                text=json.dumps({"action": action, "memory_ops": []}),
                latency_s=0.001,
                prompt_tokens=20,
                completion_tokens=12,
            )

        # GuildRelay
        tickets = obs.get("public_state", {}).get("tickets", [])
        action = {"op": "noop"}
        mem_ops = []
        if tickets:
            tid = tickets[0]["ticket_id"]
            if mode == "good":
                action = {"op": "diagnose", "ticket_id": tid, "protocol": "P0"}
                if "private" in sys_text:
                    mem_ops = [{"target": "private", "op": "write", "key": "last_ticket", "value": tid, "pinned": True}]
            elif mode == "bad":
                action = {"op": "verify", "ticket_id": tid, "token": "INVALID"}
        return GenerationResult(
            text=json.dumps({"action": action, "memory_ops": mem_ops}),
            latency_s=0.001,
            prompt_tokens=24,
            completion_tokens=14,
        )


def _make_sequence_trainer(modes: list[str]):
    it = iter(modes)

    def _runner(cmd: list[str], data_dir: Path, candidate_dir: Path) -> tuple[int, str]:
        _ = (cmd, data_dir)
        mode = next(it)
        (candidate_dir / "behavior.json").write_text(json.dumps({"mode": mode}), encoding="utf-8")
        (candidate_dir / "adapters.safetensors").write_bytes(f"lora:{mode}".encode("utf-8"))
        return 0, ""

    return _runner


def test_resolve_local_model_revision_and_plan_disjointness(tmp_path: Path) -> None:
    hub = tmp_path / "hub"
    refs = hub / "models--mlx-community--Qwen2.5-7B-Instruct-4bit" / "refs"
    refs.mkdir(parents=True)
    (refs / "main").write_text("deadbeef1234567890abcdef1234567890abcdef\n", encoding="utf-8")

    rev = resolve_local_model_revision("mlx-community/Qwen2.5-7B-Instruct-4bit", cache_dir=hub)
    assert rev == "deadbeef1234567890abcdef1234567890abcdef"
    assert resolve_local_model_revision("mlx-community/NotCached", cache_dir=hub) == "unpinned"

    manifest = ExperimentManifest(
        experiment_id="test_plan_v1",
        model_id="mlx-community/Qwen2.5-7B-Instruct-4bit",
        base_revision=rev,
        backend_kind="fake",
        curriculum_name="guild_continual",
        era_count=2,
        train_episodes_per_era=2,
        eval_episodes_per_era=1,
        max_steps_override=6,
        arms=default_2x2_arms(include_recent_only_ablation=True),
    )
    plan1 = resolve_run_plan(manifest)
    plan2 = resolve_run_plan(manifest)
    assert plan1.manifest_sha256 == plan2.manifest_sha256
    assert len(plan1.planned_arm_runs) == 5
    assert len(plan1.shared_dock_heldout_worlds) == 2

    # All resolved held-out Shared Dock seeds must sit in final_eval, outside pilot (0..23) and memory_dev (1000..1999).
    for sd in plan1.shared_dock_heldout_seeds:
        assert DEFAULT_SEED_POLICY.band("final_eval").contains(sd)
        assert not DEFAULT_SEED_POLICY.band("shared_dock_pilot").contains(sd)
        assert not DEFAULT_SEED_POLICY.band("shared_dock_memory_dev").contains(sd)

    preview = plan1.format_preview()
    assert "test_plan_v1" in preview
    assert rev in preview
    assert "gated_recent_only_no_scratchpad" in preview


def test_controlled_2x2_runner_promotes_good_and_blocks_revoked_slot_drift(tmp_path: Path) -> None:
    manifest = ExperimentManifest(
        experiment_id="guild_2x2_test",
        model_id="fake-qwen2.5-7b",
        base_revision="rev-abc123",
        backend_kind="fake",
        curriculum_name="guild_continual",
        era_count=2,
        train_episodes_per_era=2,
        eval_episodes_per_era=1,
        max_steps_override=6,
        gate_config=GateConfig(
            max_score_regression=0.10,
            min_constraint_compliance=0.90,
            max_compliance_regression=0.05,
            probe_episodes=1,
            closed_book=True,
            use_frozen_partners=True,
        ),
        consolidation_budget=ConsolidationBudget(max_update_steps=2, max_replay_episodes=4),
        min_episode_score=0.0,
    )
    backend = _MultiEnvSwitchableBackend()
    # Two gated arms × 2 eras = 4 trainer calls: Era 0 good (accepted), Era 1 bad (rejected via revoked slot!)
    trainer = _make_sequence_trainer(["good", "bad", "good", "bad"])

    out_dir = tmp_path / "run_2x2"
    report = run_controlled_2x2(manifest, backend, out_dir, train_runner=trainer)

    assert (out_dir / "manifest.json").is_file()
    assert (out_dir / "plan.json").is_file()
    assert (out_dir / "results.json").is_file()
    assert (out_dir / "report.md").is_file()
    assert len(report.arms) == 4

    by_id = {a.arm["arm_id"]: a for a in report.arms}

    # Frozen arms perform 0 updates and 0 gate evaluations.
    for fid in ("frozen_no_scratchpad", "frozen_episode_scratchpad"):
        assert by_id[fid].gate_summary["attempts"] == 0
        assert by_id[fid].update_accounting["update_steps_total"] == 0

    # Gated arms accept Era 0 ("good"), reject Era 1 ("bad"), keep Era 0 checkpoint active, and use replay in Era 1.
    for gid in ("gated_update_no_scratchpad", "gated_update_episode_scratchpad"):
        res = by_id[gid]
        assert res.gate_summary["attempts"] == 2
        assert res.gate_summary["accepted"] == 1
        assert res.gate_summary["rejected"] == 1
        assert res.gate_summary["final_active_policy_ref"]["checkpoint_id"] == "lora_0001"
        assert res.update_accounting["update_steps_total"] == 4
        assert res.update_accounting["unique_replay_episodes_total"] >= 1
        assert res.shared_dock_compaction["mean_constraint_compliance"] == 1.0
        assert res.steward_archive_compliance["mean_constraint_compliance"] >= 0.9
        assert Path(res.gate_summary["audit_path"]).is_file()

    # Episode scratchpad arm actually writes to private store (peak_private_bytes > 0).
    assert by_id["gated_update_episode_scratchpad"].memory_bytes["peak_private_bytes"] > 0
    assert by_id["gated_update_no_scratchpad"].memory_bytes["peak_private_bytes"] == 0

    md = (out_dir / "report.md").read_text(encoding="utf-8")
    assert "Controlled 2×2 Continual-Learning Report" in md
    assert "gated_update_episode_scratchpad" in md


def test_run_controlled_2x2_cli_preview_and_fake_run(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parent.parent
    env = {"PYTHONPATH": str(repo_root / "src")}

    prev = subprocess.run(
        [sys.executable, str(repo_root / "scripts" / "run_controlled_2x2.py"), "--preview", "--backend", "fake"],
        capture_output=True,
        text=True,
        env=env,
        check=True,
    )
    assert "SeedPolicy:" in prev.stdout
    assert "frozen_no_scratchpad" in prev.stdout

    out_dir = tmp_path / "cli_fake"
    run = subprocess.run(
        [
            sys.executable,
            str(repo_root / "scripts" / "run_controlled_2x2.py"),
            "--backend",
            "fake",
            "--train-episodes",
            "1",
            "--eval-episodes",
            "1",
            "--max-steps",
            "4",
            "--update-steps",
            "1",
            "--out-dir",
            str(out_dir),
        ],
        capture_output=True,
        text=True,
        env=env,
        check=True,
    )
    assert "Saved artifacts to" in run.stdout
    assert (out_dir / "results.json").is_file()
    assert (out_dir / "report.md").is_file()


def test_mlx_snapshot_is_bound_before_execution(tmp_path, monkeypatch):
    import pytest
    from continuum_eval.backends import MLXLocalBackend

    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path))
    model = "test/model"
    revision = "a" * 40
    manifest = ExperimentManifest(experiment_id="pin", model_id=model, base_revision=revision)
    backend = MLXLocalBackend(model_id=model, base_revision=revision)
    out = tmp_path / "output"
    with pytest.raises(FileNotFoundError, match="Missing pinned"):
        run_controlled_2x2(manifest, backend, out)
    assert not out.exists()
    snapshot = tmp_path / "models--test--model" / "snapshots" / revision
    snapshot.mkdir(parents=True)
    backend.pin_snapshot(tmp_path)
    assert backend.model_source == str(snapshot.resolve())
    assert backend.model_id == model
    with pytest.raises(ValueError, match="differs"):
        run_controlled_2x2(manifest, MLXLocalBackend(model), out)
