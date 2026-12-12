"""Optional integration tests against the published MASEval package."""

import json
from dataclasses import replace

import pytest

pytest.importorskip("maseval")

from maseval import AgentAdapter

from continuum_eval import RegimeSpec
from continuum_eval.envs.shared_dock import SharedDockPartner, revoked_reservation_scenario
from continuum_eval.maseval_bridge import MASEvalPolicy, SharedDockBenchmark
from continuum_eval.seeds import DEFAULT_SEED_POLICY
from examples.compare_dock_memory import compare
from flock_flow.artifacts import freeze_suite


def scripted(_seed):
    return SharedDockPartner("scripted")


def test_maseval_matches_native_actions_and_scores_in_every_memory_trial():
    assert compare(check_maseval=True) == compare()


def test_maseval_uses_frozen_worlds_and_records_per_repeat_failures():
    world = revoked_reservation_scenario(1000)
    world = replace(world, jobs=(replace(world.jobs[0], points=23), world.jobs[1]))
    suite = freeze_suite([world])
    regime = RegimeSpec("custom_dock", "shared_dock", "Pinned custom world", {"protocol": "handoff"})
    benchmark = SharedDockBenchmark(regime, dict.fromkeys(("dock", "A", "B"), scripted), progress_bar=False)
    report, = benchmark.run_suite(suite)
    assert report["eval"][0]["metrics"]["optimal_points"] == 32
    assert report["error"] is None

    def fail(_seed):
        raise RuntimeError("agent unavailable")

    benchmark = SharedDockBenchmark(regime, {"dock": scripted, "A": fail, "B": scripted}, progress_bar=False)
    report, = benchmark.run_suite(suite)
    assert report["status"] == "setup_failed"
    assert report["eval"] is None


def test_mixed_roster_resets_external_agent_without_publishing_its_prompts():
    sessions = []

    class ExternalAdapter(AgentAdapter):
        def _run_agent(self, query):
            messages = json.loads(query)["messages"]
            self.agent.append(messages)
            return json.dumps({"action": {"assignments": []}, "message": {"message": "hello"}})

    def open_session():
        received = []
        sessions.append(received)
        return ExternalAdapter(received, "external")

    benchmark = SharedDockBenchmark(
        RegimeSpec("reset", "shared_dock", "Reset control", {"memory_variant": "revoked_reservation"}),
        {"dock": scripted, "A": lambda _seed: MASEvalPolicy("external", open_session), "B": scripted},
        seed=42, n_task_repeats=2, progress_bar=False,
    )
    reports = benchmark.run_suite(freeze_suite([revoked_reservation_scenario(1000)]))
    assert [report["status"] for report in reports] == ["success", "success"]
    assert [len(session) for session in sessions] == [1, 3, 1, 3]
    assert [message["role"] for message in sessions[1][0]] == ["system", "user"]
    resumed = json.loads(sessions[1][0][-1]["content"])
    assert "eligible_slots" not in resumed["private_state"]["observation"]["jobs"][0]
    assert resumed["messages"] == []
    traces = reports[0]["traces"]["environment"]
    assert set(traces["seat_actions"]["A"][0]) == {"step", "phase", "action", "message", "output_tokens"}
    assert "private_state" not in json.dumps(traces)
    assert "eligible_slots" in traces["seat_actions"]["B"][0]["message"]["message"]
    configurations = [report["config"]["environment"] for report in reports]
    assert [config["world_seed"] for config in configurations] == [1000, 1000]
    assert configurations[0]["roster"]["A"]["sampling_seed"] != configurations[1]["roster"]["A"]["sampling_seed"]


def test_maseval_checks_the_named_world_seed_band():
    suite = freeze_suite([revoked_reservation_scenario(1000)])
    regime = RegimeSpec("seed_check", "shared_dock", "Seed check", {})
    roster = dict.fromkeys(("dock", "A", "B"), scripted)
    dev_report, = SharedDockBenchmark(
        regime, roster, seed_band="shared_dock_memory_dev", progress_bar=False,
    ).run_suite(suite)
    assert dev_report["status"] == "success"
    assert dev_report["eval"][0]["seed_policy_sha256"] == DEFAULT_SEED_POLICY.fingerprint()
    final_report, = SharedDockBenchmark(
        regime, roster, seed_band="final_eval", progress_bar=False,
    ).run_suite(suite)
    assert final_report["status"] == "setup_failed"
    assert "belongs to 'shared_dock_memory_dev'" in final_report["error"]["error_message"]
