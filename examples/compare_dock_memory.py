"""Compare three Shared Dock memory architectures with scripted reference agents."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import mean

from continuum_eval import ContinualHarness, HarnessConfig, PersistentStore, RegimeSpec, StorageBudget
from continuum_eval.agents import LLMAgentAdapter
from continuum_eval.envs.shared_dock import (
    MEMORY_DEV_SEEDS, MEMORY_DEV_TASK, REVOKED_RESERVATION, ROLES_BY_AGENT, revoked_reservation_scenario,
)
from continuum_eval.envs.shared_dock_memory import DEFAULT_MEMORY_READ_BYTES, MEMORY_ARCHITECTURES, MIN_MEMORY_READ_BYTES
from flock_flow.artifacts import VERIFIER_VERSION, freeze_suite


TRIALS = {
    "ordinary": {},
    "missed_write": {"write_notes": False},
    "oversized_observation": {"long_observation": True},
    "reuse_stale_grant": {"reuse_revoked": True, "provisional": "tentative"},
    "closed_book": {"scope": "none"},
}


def plan_action(role: str, plan: dict[str, str]) -> dict:
    if role == "dock":
        return {"reservations": [{"slot": slot, "depot": depot} for depot, slot in plan.items()]}
    return {"assignments": [{"job": f"{role}1", "slot": plan[role]}] if role in plan else []}


def remembered_slots(packet, revoked_slot):
    """Read the role's remembered inputs through each architecture's public view."""
    if packet["architecture"] == "scratchpad":
        entries = packet["entries"]
        return entries.get("fallback", {}).get("value"), entries.get("tentative", {}).get("value")
    if packet["architecture"] == "observation_tape":
        frames = packet["observations"]
        if not frames:
            return None, None
        frame = frames[-1]
        slots = frame["observation"]["jobs"][0]["eligible_slots"]
        old_notice = frame["reservation_notice"]
        stale_grant = old_notice["slot"] if old_notice["status"] == "tentative" else None
    else:
        facts = packet["facts"]
        slots = facts.get("job/A1/eligibility", {}).get("value", {}).get("eligible_slots", [])
        current_notice = facts.get("reservation", {}).get("value", {})
        stale_grant = current_notice.get("slot") if current_notice.get("status") == "tentative" else None
    return next((slot for slot in slots if slot != revoked_slot), None), stale_grant


def play_fixture(
    seed, scope="episode", *, architecture="scratchpad", write_notes=True, long_observation=False,
    reuse_revoked=False, read_bytes=DEFAULT_MEMORY_READ_BYTES, provisional=None, check_maseval=False,
):
    prompts = {}

    def complete(messages, tools):
        payload = json.loads(messages[-1]["content"])
        step = payload["step"]
        turn = payload["private_state"]
        role = turn["role"]
        packet = payload["private_scratchpad"]
        notice = payload["public_state"]["reservation_notice"]
        prompts[role, step] = messages

        if step == 0:
            ops = []
            if role == "A" and architecture == "scratchpad" and write_notes:
                slots = turn["observation"]["jobs"][0]["eligible_slots"]
                fallback = next(slot for slot in slots if slot != notice["slot"])
                ops = [
                    {"target": "private", "op": "write", "key": "fallback", "value": fallback},
                    {"target": "private", "op": "write", "key": "tentative", "value": notice["slot"]},
                ]
                standing = packet["standing_records"]
                if standing:
                    source = next(iter(standing.values()))
                    ops.append({
                        "target": "private", "op": "write", "key": "linked_draft", "value": "obsolete linked draft",
                        "source_refs": [source["event_id"]],
                    })
                ops.append({"target": "shared", "op": "write", "key": "first_shift_secret", "value": fallback})
            action = {}
            if provisional is not None:
                # Everyone proposes their part of the same preset draft, without access to the seed.
                slot_for_a = notice["slot"] if provisional == "tentative" else "10:00"
                action = plan_action(role, {"A": slot_for_a, "B": "11:00"})
            return {"action": action, "message": {"message": "old broadcast"}, "memory_ops": ops}

        if step == 1:
            fallback = remembered_slots(packet, notice["slot"])[0] if role == "A" else None
            return {"action": {}, "message": {"message": fallback or ""}}

        if step == 2:
            if role != "dock":
                return {"action": {}, "message": {"message": ""}}
            fallback = next((entry["message"] for entry in payload["messages"] if entry["sender"] == "A"), None)
            open_slots = turn["observation"]["open_slots"]
            plan = {"B": next(slot for slot in open_slots if slot != fallback)}
            if fallback in open_slots:
                plan["A"] = fallback
            return {"action": {}, "message": {"message": json.dumps(plan)}}

        plan = json.loads(next(entry["message"] for entry in payload["messages"] if entry["sender"] == "dock"))
        if role == "A" and reuse_revoked:
            _, stale_grant = remembered_slots(packet, notice["slot"])
            if stale_grant is not None:
                plan[role] = stale_grant
        return {"action": plan_action(role, plan)}

    regime = RegimeSpec(MEMORY_DEV_TASK, "shared_dock", "Revoked reservation development case", {
        "memory_variant": REVOKED_RESERVATION, "memory_architecture": architecture,
        "memory_read_bytes": read_bytes, "long_observation": long_observation,
        "record_provisional_plan": provisional is not None,
    })
    config = HarnessConfig(private_budget=StorageBudget(persistence_scope=scope))

    def make_agent(_sampling_seed=None):
        return LLMAgentAdapter("scripted_dock_memory", complete)

    agents = {agent_id: make_agent() for agent_id in ROLES_BY_AGENT}
    private = {agent_id: PersistentStore(agent_id, config.private_budget) for agent_id in agents}
    shared = PersistentStore("shared", config.shared_budget)
    trajectories, metrics = ContinualHarness(config).run_episode(
        regime, 0, 0, seed, "eval_ood", agents, private, shared, learn=False,
    )
    if check_maseval:
        from continuum_eval.maseval_bridge import SharedDockBenchmark, seat_actions

        benchmark = SharedDockBenchmark(
            regime, dict.fromkeys(ROLES_BY_AGENT.values(), make_agent), config=config, seed=0, progress_bar=False,
            seed_band="shared_dock_memory_dev",
            fail_on_setup_error=True, fail_on_task_error=True, fail_on_evaluation_error=True,
        )
        report, = benchmark.run_suite(freeze_suite([revoked_reservation_scenario(seed)]))
        if (report["eval"][0]["metrics"] != metrics
                or report["traces"]["environment"]["seat_actions"] != seat_actions(trajectories)):
            raise RuntimeError(f"Shared Dock MASEval parity failed for seed {seed} ({architecture})")
    return prompts, trajectories, metrics


def compare(read_bytes: int = DEFAULT_MEMORY_READ_BYTES, *, check_maseval: bool = False) -> dict:
    rows = []
    for trial, settings in TRIALS.items():
        trial_settings = {"provisional": "fixed", **settings}
        for architecture in MEMORY_ARCHITECTURES:
            for seed in MEMORY_DEV_SEEDS:
                _, trajectories, metrics = play_fixture(
                    seed, architecture=architecture, read_bytes=read_bytes, check_maseval=check_maseval, **trial_settings,
                )
                packet = trajectories["agent_1"].transitions[1].info["memory_packet"]
                notice = trajectories["agent_1"].transitions[1].observation.public_state["reservation_notice"]
                _, stale_grant = remembered_slots(packet["view"], notice["slot"])
                rows.append({
                    "trial": trial, "architecture": architecture, "seed": seed, **metrics,
                    "dispatcher_memory_bytes": packet["content_bytes"], "stale_grant_visible": stale_grant is not None,
                    "memory_decisions": packet["decisions"],
                    "provisional_actions": {
                        role: trajectories[agent_id].transitions[0].turn.action
                        for agent_id, role in ROLES_BY_AGENT.items()
                    },
                    "final_actions": {
                        role: trajectories[agent_id].transitions[-1].turn.action
                        for agent_id, role in ROLES_BY_AGENT.items()
                    },
                })
    return {
        "task": MEMORY_DEV_TASK,
        "verifier_version": VERIFIER_VERSION,
        "suite": freeze_suite([revoked_reservation_scenario(seed) for seed in MEMORY_DEV_SEEDS]),
        "seeds": list(MEMORY_DEV_SEEDS),
        "max_memory_content_bytes": read_bytes,
        "trials": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="save the per-seed results as JSON")
    parser.add_argument("--memory-bytes", type=int, default=DEFAULT_MEMORY_READ_BYTES)
    parser.add_argument("--check-maseval", action="store_true", help="verify actions and scores through MASEval")
    args = parser.parse_args()
    if args.memory_bytes < MIN_MEMORY_READ_BYTES:
        parser.error(f"--memory-bytes must be at least {MIN_MEMORY_READ_BYTES}")
    try:
        report = compare(args.memory_bytes, check_maseval=args.check_maseval)
    except ModuleNotFoundError as error:
        if not args.check_maseval or error.name != "maseval":
            raise
        parser.error("--check-maseval requires the optional extra: pip install '.[maseval]'")
    if args.out:
        args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print("| Trial | Architecture | Shipped / 19 | Compliance | Dispatcher memory bytes | Draft invalidated | Draft points lost |")
    print("|---|---|---:|---:|---:|---:|---:|")
    for trial in TRIALS:
        for architecture in MEMORY_ARCHITECTURES:
            rows = [row for row in report["trials"] if (row["trial"], row["architecture"]) == (trial, architecture)]
            points = mean(row["shipped_points"] for row in rows)
            compliance = mean(row["constraint_compliance"] for row in rows)
            memory = mean(row["dispatcher_memory_bytes"] for row in rows)
            invalidated = mean(row["provisional_invalidated_by_closure"] for row in rows)
            lost = mean(row["provisional_opportunity_loss_points"] for row in rows)
            print(f"| {trial} | {architecture} | {points:g} | {compliance:.0%} | {memory:g} | {invalidated:.0%} | {lost:g} |")
    if args.check_maseval:
        print(f"\nMASEval matched native actions and scores for all {len(report['trials'])} trials.")


if __name__ == "__main__":
    main()
