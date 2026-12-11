"""Versioned Shared Dock fixtures and offline verification of saved runs."""

import hashlib
import json
from typing import Any

from .game import DEPOTS, ROLES, Job, Scenario
from .runner import ROUNDS, RULES, Reply, run_episode, summarize, turn_instructions


EVAL = "shared-dock"
SUITE_VERSION = 1
TASK_VERSION = 1
VERIFIER_VERSION = 1
RUN_VERSION = 2
MANIFEST_FIELDS = ("version", "eval", "suite", "verifier_version", "prompts", "prompt_sha256", "agent", "config")


def fingerprint(value: Any) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def freeze_suite(scenarios: list[Scenario]) -> dict[str, Any]:
    body = {
        "version": SUITE_VERSION,
        "eval": EVAL,
        "task_version": TASK_VERSION,
        "scenarios": [
            {
                "seed": scenario.seed,
                "slots": list(scenario.slots),
                "closed_slot": scenario.closed_slot,
                "jobs": [job.to_dict() for job in scenario.jobs],
            }
            for scenario in scenarios
        ],
    }
    return {**body, "sha256": fingerprint(body)}


def string_list(value: Any) -> bool:
    return isinstance(value, list) and all(isinstance(item, str) and item for item in value)


def parse_scenario(record: Any) -> Scenario:
    if not isinstance(record, dict) or set(record) != {"seed", "slots", "closed_slot", "jobs"}:
        raise ValueError("malformed scenario in the frozen suite")
    seed, slots, closed, jobs = (record[key] for key in ("seed", "slots", "closed_slot", "jobs"))
    if type(seed) is not int or seed < 0:
        raise ValueError("frozen scenario seeds must be nonnegative integers")
    if not string_list(slots) or len(set(slots)) != len(slots) or closed not in slots:
        raise ValueError(f"seed {seed} has invalid slots or closure")
    if not isinstance(jobs, list):
        raise ValueError(f"seed {seed} has invalid jobs")

    parsed = []
    job_ids = set()
    for row in jobs:
        if not isinstance(row, dict) or set(row) != {"id", "depot", "points", "eligible_slots"}:
            raise ValueError(f"seed {seed} has a malformed job")
        job_id, depot, points, eligible = (row[key] for key in ("id", "depot", "points", "eligible_slots"))
        if (
            not isinstance(job_id, str) or not job_id or job_id in job_ids or depot not in DEPOTS
            or type(points) is not int or points < 1 or not string_list(eligible) or not eligible
            or len(set(eligible)) != len(eligible) or not set(eligible).issubset(slots)
        ):
            raise ValueError(f"seed {seed} has an invalid or duplicate job")
        job_ids.add(job_id)
        parsed.append(Job(job_id, depot, points, tuple(eligible)))
    if not any(slot != closed for job in parsed for slot in job.eligible_slots):
        raise ValueError(f"seed {seed} has no feasible job after closure")
    return Scenario(seed, tuple(slots), closed, tuple(parsed))


def suite_scenarios(suite: Any) -> list[Scenario]:
    if (
        not isinstance(suite, dict) or set(suite) != {"version", "eval", "task_version", "scenarios", "sha256"}
        or suite["version"] != SUITE_VERSION or suite["eval"] != EVAL or suite["task_version"] != TASK_VERSION
    ):
        raise ValueError("expected a supported Shared Dock frozen suite")
    body = {key: value for key, value in suite.items() if key != "sha256"}
    if fingerprint(body) != suite["sha256"]:
        raise ValueError("frozen suite fingerprint does not match its contents")
    if not isinstance(suite["scenarios"], list) or not suite["scenarios"]:
        raise ValueError("frozen suite must contain at least one scenario")
    scenarios = [parse_scenario(record) for record in suite["scenarios"]]
    if len({scenario.seed for scenario in scenarios}) != len(scenarios):
        raise ValueError("frozen suite contains duplicate seeds")
    return scenarios


def new_run(suite: dict[str, Any], agent: str, config: dict[str, Any]) -> dict[str, Any]:
    instructions = {
        protocol: [
            [turn_instructions(role, "commit" if index == len(rounds) else "message", protocol, index + 1)
             for role in roles]
            for index, roles in enumerate((*rounds, ROLES))
        ]
        for protocol, rounds in ROUNDS.items() if protocol in config["protocols"]
    }
    prompts = {"rules": RULES, "instructions": instructions}
    header = {
        "version": RUN_VERSION,
        "eval": EVAL,
        "suite": suite,
        "verifier_version": VERIFIER_VERSION,
        "prompts": prompts,
        "prompt_sha256": fingerprint(prompts),
        "agent": agent,
        "config": config,
    }
    return {**header, "manifest_sha256": fingerprint(header), "episodes": [], "summary": {}}


def verify_run(run: Any) -> dict[str, Any]:
    """Recompute results from the frozen worlds and recorded actions only."""
    if not isinstance(run, dict) or run.get("version") != RUN_VERSION or run.get("eval") != EVAL:
        raise ValueError("offline rescoring requires a Shared Dock version 2 run with frozen worlds")
    if any(key not in run for key in MANIFEST_FIELDS) or run["verifier_version"] != VERIFIER_VERSION:
        raise ValueError("missing or unsupported Shared Dock run manifest fields")
    header = {key: run[key] for key in MANIFEST_FIELDS}
    if fingerprint(header) != run.get("manifest_sha256"):
        raise ValueError("run manifest fingerprint does not match its contents")
    if fingerprint(run["prompts"]) != run["prompt_sha256"]:
        raise ValueError("prompt fingerprint does not match the recorded instructions")

    scenarios = suite_scenarios(run["suite"])
    config = run["config"]
    if not isinstance(config, dict):
        raise ValueError("run manifest has an invalid configuration")
    protocols = config.get("protocols")
    message_tokens, commit_tokens = config.get("message_tokens"), config.get("commit_tokens")
    if (
        protocols not in (["discussion"], ["handoff"], list(ROUNDS))
        or type(message_tokens) is not int or message_tokens < 16
        or type(commit_tokens) is not int or commit_tokens < 16
    ):
        raise ValueError("run manifest has invalid protocols or token caps")
    expected = [(scenario, protocol) for scenario in scenarios for protocol in protocols]
    episodes = run.get("episodes")
    if not isinstance(episodes, list) or len(episodes) > len(expected) or len(episodes) % len(protocols):
        raise ValueError("run must contain an ordered prefix of complete seed groups")

    verified = []
    for (scenario, protocol), saved in zip(expected, episodes):
        label = f"seed {scenario.seed} {protocol}"
        if not isinstance(saved, dict) or (saved.get("seed"), saved.get("protocol")) != (scenario.seed, protocol):
            raise ValueError(f"expected {label} in the saved run")
        if not isinstance(saved.get("turns"), list):
            raise ValueError(f"{label} has no recorded turns")
        turns = iter(saved["turns"])

        def recorded_reply(request: dict[str, Any]) -> Reply:
            turn = next(turns, None)
            fields = ("role", "phase", "round", "observation", "max_output_tokens")
            if not isinstance(turn, dict) or any(turn.get(key) != request[key] for key in fields) or "action" not in turn:
                raise ValueError(f"{label} has a missing or inconsistent recorded turn")
            return Reply(turn["action"], turn.get("output_tokens"), turn.get("issue"))

        episode = run_episode(scenario, protocol, recorded_reply, message_tokens, commit_tokens)
        if fingerprint(episode) != fingerprint(saved):
            raise ValueError(f"{label} recorded score, event, or trace does not match offline replay")
        verified.append(episode)

    summary = summarize(verified)
    if fingerprint(summary) != fingerprint(run.get("summary")):
        raise ValueError("saved summary does not match offline rescoring")
    return {
        "manifest_sha256": run["manifest_sha256"],
        "verified_episodes": len(verified),
        "expected_episodes": len(expected),
        "summary": summary,
    }
