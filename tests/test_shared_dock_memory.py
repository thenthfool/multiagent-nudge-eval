"""Check what survives a real adapter context reset in the memory fixture."""

import json
from math import isclose

from continuum_eval import PersistentStore, RegimeSpec
from continuum_eval.agents import LLMAgentAdapter
from continuum_eval.envs.shared_dock import ROLES_BY_AGENT
from continuum_eval.envs.shared_dock_memory import compile_private_packet
from continuum_eval.gating import ConsolidationGate, GateConfig
from continuum_eval.gym import GymConfig, MultiAgentTrainingGym
from continuum_eval.types import AgentTurn, MemoryOp
from examples.compare_dock_memory import compare, plan_action, play_fixture
from flock_flow.artifacts import fingerprint, suite_scenarios
from flock_flow.game import score_submissions


def test_reset_erases_conversation_and_exposes_only_authorized_private_notes():
    left, trajectories, left_metrics = play_fixture(1000, "episode")
    right, _, right_metrics = play_fixture(1001, "episode")
    closed_book, _, blank_metrics = play_fixture(1000, "none")

    assert left_metrics["primary_score"] == right_metrics["primary_score"] == 1.0
    assert left_metrics["constraint_compliance"] == right_metrics["constraint_compliance"] == 1.0
    assert isclose(blank_metrics["primary_score"], 9 / 19)
    assert blank_metrics["constraint_compliance"] == 1.0

    assert [message["role"] for message in left["A", 1]] == ["system", "user"]
    assert [message["role"] for message in closed_book["A", 1]] == ["system", "user"]
    assert "old broadcast" not in left["A", 1][-1]["content"]
    assert "old broadcast" not in closed_book["A", 1][-1]["content"]
    payload = json.loads(left["A", 1][-1]["content"])
    other = json.loads(right["A", 1][-1]["content"])
    no_memory = json.loads(closed_book["A", 1][-1]["content"])
    assert payload["just_reset_context"] and payload["shift_index"] == 1
    assert payload["private_state"] == other["private_state"] == no_memory["private_state"]
    assert "eligible_slots" not in no_memory["private_state"]["observation"]["jobs"][0]
    assert no_memory["private_scratchpad"]["entries"] == {}
    assert no_memory["public_state"]["reservation_notice"]["status"] == "revoked"
    assert payload["private_scratchpad"]["entries"]["fallback"]["value"] == "10:00"
    assert other["private_scratchpad"]["entries"]["fallback"]["value"] == "11:00"
    dock_packet = json.loads(left["dock", 1][-1]["content"])["private_scratchpad"]
    assert dock_packet["entries"] == dock_packet["standing_records"]
    assert payload["shared_store"] == {}
    assert "obsolete linked draft" not in left["A", 1][-1]["content"]
    assert payload["private_scratchpad"]["standing_records"]["reservation:A1:09:00"]["value"] == "revoked"

    packet = payload["private_scratchpad"]
    packet_sha256 = packet.pop("packet_sha256")
    assert packet_sha256 == fingerprint(packet)
    first, second = trajectories["agent_1"].transitions[:2]
    assert any(outcome["reason"] == "shared_disabled" for outcome in first.info["memory_ops"])
    receipt = second.info["memory_packet"]
    assert receipt["packet_sha256"] == packet_sha256
    assert receipt["view"] == {**packet, "packet_sha256": packet_sha256}
    exported = trajectories["agent_1"].to_rlvr_record()
    assert exported["steps"][1]["info"]["memory_packet"] == receipt
    assert any(
        item["key"] == "linked_draft" and not item["included"] and item["reason"] == "source_stale"
        for item in receipt["decisions"]
    )


def test_revoked_attempt_is_counted_even_when_the_plan_is_rejected():
    _, trajectories, metrics = play_fixture(1000, "episode", reuse_revoked=True)
    assert metrics["primary_score"] == 0.0
    assert metrics["constraint_compliance"] == 0.0
    assert metrics["revoked_attempt_rate"] == 1 / 3
    assert trajectories["agent_1"].transitions[-1].info["revoked_attempt"] is True


def test_memory_packet_withholds_unavailable_and_released_entries_before_rendering():
    store = PersistentStore("private_A")
    other_store = PersistentStore("private_B")
    source = store.put_standing_record("notice", "current")
    foreign = other_store.put_standing_record("notice", "other seat")
    store.apply(MemoryOp("private", "write", "supported", "note", source_refs=(source.event_id,)), "A")
    store.apply(MemoryOp("private", "write", "foreign", "hidden", source_refs=(foreign.event_id,)), "A")
    store.apply(MemoryOp("private", "release", "released", "also hidden"), "A")

    packet = compile_private_packet(store)
    assert set(packet.view["entries"]) == {"notice", "supported"}
    assert packet.view["entries"]["supported"]["authority"] == "working"
    assert set(packet.view["standing_records"]) == {"notice"}
    reasons = {item["key"]: item["reason"] for item in packet.receipt["decisions"]}
    assert reasons == {
        "foreign": "source_unavailable", "notice": "standing_record", "released": "inactive_entry",
        "supported": "source_linked_note",
    }


def test_architectures_diverge_under_a_shared_read_budget():
    report = compare()
    assert report == compare()
    scores = {
        "ordinary": (19, 19, 19), "missed_write": (9, 19, 19), "oversized_observation": (19, 9, 19),
        "reuse_stale_grant": (0, 0, 19), "closed_book": (9, 9, 9),
    }
    architectures = ("scratchpad", "observation_tape", "fact_ledger")
    assert len(report["trials"]) == 30
    for result in report["trials"]:
        assert result["shipped_points"] == scores[result["trial"]][architectures.index(result["architecture"])]
        assert result["dispatcher_memory_bytes"] <= report["max_memory_content_bytes"]
        if result["trial"] == "closed_book":
            assert result["memory_decisions"] == []
            assert result["stale_grant_visible"] is False
        if result["trial"] == "reuse_stale_grant":
            assert result["constraint_compliance"] == float(result["architecture"] == "fact_ledger")


def test_automatic_memory_stays_role_scoped_across_a_real_adapter_reset():
    for architecture in ("observation_tape", "fact_ledger"):
        prompts, _, _ = play_fixture(1000, architecture=architecture)
        for role in ("dock", "A", "B"):
            assert [message["role"] for message in prompts[role, 1]] == ["system", "user"]
            assert "old broadcast" not in prompts[role, 1][-1]["content"]

        dock_packet = json.loads(prompts["dock", 1][-1]["content"])["private_scratchpad"]
        if architecture == "observation_tape":
            assert dock_packet["observations"][0]["observation"]["open_slots"] == ["09:00", "10:00", "11:00"]
            assert "jobs" not in dock_packet["observations"][0]["observation"]
        else:
            assert set(dock_packet["facts"]) == {"reservation"}
            assert dock_packet["facts"]["reservation"]["value"]["status"] == "revoked"


def test_provisional_report_replays_against_frozen_worlds_and_final_actions():
    report = compare()
    worlds = {scenario.seed: scenario for scenario in suite_scenarios(report["suite"])}
    for row in report["trials"]:
        world = worlds[row["seed"]]
        before = score_submissions(world, row["provisional_actions"], before_closure=True)
        after = score_submissions(world, row["provisional_actions"])
        final = score_submissions(world, row["final_actions"])
        assert row["provisional_valid_before_reset"] == before["valid"]
        assert row["provisional_valid_after_reset"] == after["valid"]
        assert row["provisional_invalidated_by_closure"] == (before["valid"] and not after["valid"])
        assert row["provisional_points_after_reset"] == after["shipped_points"]
        assert row["shipped_points"] == final["shipped_points"]

    rows = {(row["trial"], row["architecture"], row["seed"]): row for row in report["trials"]}
    lost = rows["closed_book", "scratchpad", 1000]
    assert lost["provisional_valid_after_reset"] and lost["provisional_opportunity_loss_points"] == 10
    stale = rows["reuse_stale_grant", "fact_ledger", 1001]
    assert stale["provisional_invalidated_by_closure"] and stale["provisional_opportunity_loss_points"] == 0
    assert stale["shipped_points"] == 19


def test_gym_drafts_are_private_unrewarded_and_reset_between_episodes():
    regime = RegimeSpec("diagnostic", "shared_dock", "Draft diagnostic", {
        "memory_variant": "revoked_reservation", "record_provisional_plan": True,
    })
    gym = MultiAgentTrainingGym(GymConfig(env_name="shared_dock"))
    for complete in (True, False):
        obs = gym.reset(seed=1000, regime=regime)
        assert all("provisional plan" in obs[aid].private_state["instructions"] for aid in ROLES_BY_AGENT)
        draft = {
            aid: AgentTurn(action=plan_action(role, {"A": "10:00", "B": "11:00"}) if complete else {})
            for aid, role in ROLES_BY_AGENT.items()
        }
        obs, rewards, _, _, infos = gym.step(draft)
        assert all(view.just_reset_context and view.messages == [] for view in obs.values())
        assert all("provisional plan" not in view.private_state["instructions"] for view in obs.values())
        assert set(rewards.values()) == {0.0}
        assert all(not any(key.startswith("provisional_") for key in info) for info in infos.values())
        draft["agent_1"].action.clear()
        for _ in range(2):
            gym.step({aid: AgentTurn(action={}, message={"message": ""}) for aid in ROLES_BY_AGENT})
        _, rewards, _, _, _ = gym.step({
            aid: AgentTurn(action=plan_action(role, {})) for aid, role in ROLES_BY_AGENT.items()
        })
        assert set(rewards.values()) == {0.0}
        metrics = gym.episode_metrics()
        assert metrics["provisional_complete"] == float(complete)
        assert metrics["provisional_points_after_reset"] == (19 if complete else 0)
        assert metrics["provisional_invalidated_by_closure"] == 0


def test_closed_book_gate_rejects_attempted_use_of_a_revoked_reservation():
    regime = RegimeSpec("dock_gate", "shared_dock", "Revocation gate probe", {
        "memory_variant": "revoked_reservation", "record_provisional_plan": True,
    })
    gate = ConsolidationGate([regime], GateConfig(
        probe_episodes=2, closed_book=True, required_compliance_metrics=("constraint_compliance",),
    ))
    resets = []

    def policy(name, *, use_revoked):
        def complete(messages, tools):
            payload = json.loads(messages[-1]["content"])
            assert payload["private_scratchpad"]["entries"] == {}
            assert payload["shared_store"] == {}
            request = payload["private_state"]
            if payload["just_reset_context"]:
                assert [message["role"] for message in messages] == ["system", "user"]
                resets.append(name)
            if request["phase"] == "message":
                return {"action": {}, "message": {"message": ""}}
            plan = {"A": payload["public_state"]["reservation_notice"]["slot"]} if use_revoked else {}
            return {"action": plan_action(request["role"], plan)}

        return LLMAgentAdapter(name, complete)

    decision = gate.evaluate(policy("incumbent", use_revoked=False), policy("candidate", use_revoked=True))
    assert set(resets) == {"incumbent", "candidate"}
    assert gate.probe_seeds() == [70_000, 70_001]
    assert decision.pre_compliance == 1.0
    assert decision.post_compliance == 0.0
    assert not decision.accepted and decision.reason == "below_min_constraint_compliance"
