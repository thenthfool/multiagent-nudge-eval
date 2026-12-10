"""Agent backends for offline demos, local adapters, and OpenAI models."""

import json
import subprocess
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from .game import Job, optimal_schedule
from .runner import AgentError, Reply


def message_rows(message: str, key: str) -> list[dict[str, Any]] | None:
    try:
        payload = json.loads(message)
    except ValueError:
        return None
    rows = payload.get(key) if isinstance(payload, dict) else None
    if isinstance(rows, list) and all(isinstance(row, dict) for row in rows):
        return rows
    return None


def dock_proposal(messages: list[dict[str, Any]]) -> list[dict[str, str]]:
    for message in reversed(messages):
        if message["sender"] != "dock" or message["round"] < 2:
            continue
        rows = message_rows(message["message"], "plan")
        if rows is not None and all(
            isinstance(row.get(key), str) for row in rows for key in ("job", "depot", "slot")
        ):
            return rows
    return []


def reported_jobs(messages: list[dict[str, Any]]) -> list[Job]:
    jobs = {}
    for message in messages:
        depot = message["sender"]
        if depot == "dock" or message["round"] != 1:
            continue
        for row in message_rows(message["message"], "jobs") or []:
            job_id, points, slots = row.get("id"), row.get("points"), row.get("eligible_slots")
            if (
                isinstance(job_id, str)
                and row.get("depot") == depot
                and type(points) is int and points > 0
                and isinstance(slots, list) and all(isinstance(slot, str) for slot in slots)
            ):
                jobs.setdefault(job_id, Job(job_id, depot, points, tuple(slots)))
    return list(jobs.values())


def scripted_agent(turn: dict[str, Any], *, use_matching: bool = False) -> Reply:
    role = turn["role"]
    observation = turn["observation"]
    if turn["phase"] == "commit":
        plan = dock_proposal(turn["messages"])
        if role == "dock":
            return Reply({"reservations": [{"slot": row["slot"], "depot": row["depot"]} for row in plan]})
        return Reply({"assignments": [{"job": row["job"], "slot": row["slot"]} for row in plan if row["depot"] == role]})

    if role != "dock" and turn["round"] == 1:
        return Reply({"message": json.dumps(observation, separators=(",", ":"))})
    if role == "dock" and turn["round"] == 1:
        return Reply({"message": f"Initial open slots: {', '.join(observation['open_slots'])}."})
    if role == "dock" and turn["round"] == 2:
        jobs = reported_jobs(turn["messages"])
        if use_matching:
            _, assignments = optimal_schedule(tuple(jobs), tuple(observation["open_slots"]))
        else:
            assignments = {}
            free_slots = set(observation["open_slots"])
            for job in sorted(jobs, key=lambda job: (-job.points, job.id)):
                eligible = free_slots.intersection(job.eligible_slots)
                if eligible:
                    slot = min(eligible)
                    free_slots.remove(slot)
                    assignments[job.id] = slot
        depots = {job.id: job.depot for job in jobs}
        plan = [{"job": job, "depot": depots[job], "slot": slot} for job, slot in assignments.items()]
        return Reply({"message": json.dumps({"closed_slot": observation["closed_slot"], "plan": plan})})
    return Reply({"message": ""})


def command_agent(turn: dict[str, Any], *, command: list[str], timeout: float) -> Reply:
    try:
        process = subprocess.run(
            command, input=json.dumps(turn), text=True, encoding="utf-8",
            capture_output=True, timeout=timeout, check=True,
        )
    except subprocess.TimeoutExpired as error:
        raise AgentError(f"agent command timed out after {timeout:g} seconds") from error
    except subprocess.CalledProcessError as error:
        raise AgentError(f"agent command exited with status {error.returncode}") from error
    except (OSError, UnicodeError) as error:
        raise AgentError(f"agent command could not run: {error}") from error

    try:
        reply = json.loads(process.stdout)
    except ValueError as error:
        raise AgentError("agent command must write exactly one JSON response to stdout") from error
    if not isinstance(reply, dict) or "action" not in reply or type(reply.get("output_tokens")) is not int:
        raise AgentError("agent command must return an action and an integer output_tokens count")
    return Reply(reply["action"], reply["output_tokens"])


def openai_agent(turn: dict[str, Any], *, model: str, api_key: str, timeout: float) -> Reply:
    data = {
        "model": model,
        "store": False,
        "instructions": f"{turn['rules']}\n{turn['instructions']}",
        "input": json.dumps({key: turn[key] for key in ("role", "protocol", "round", "observation", "messages")}),
        "max_output_tokens": turn["max_output_tokens"],
        "text": {"format": {"type": "json_object"}},
    }
    request = Request(
        "https://api.openai.com/v1/responses",
        data=json.dumps(data).encode("utf-8"),
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urlopen(request, timeout=timeout) as response:
            result = json.load(response)
    except HTTPError as error:
        raise AgentError(f"OpenAI Responses API returned HTTP {error.code}") from error
    except (URLError, TimeoutError, ValueError) as error:
        raise AgentError(f"OpenAI response could not be read: {error}") from error

    usage = result.get("usage") or {}
    tokens = usage.get("output_tokens")
    if type(tokens) is not int:
        raise AgentError("OpenAI response did not include output token usage")
    if result.get("status") == "incomplete":
        reason = (result.get("incomplete_details") or {}).get("reason", "unknown reason")
        return Reply(None, tokens, f"model response incomplete ({reason})")
    if result.get("status") != "completed":
        raise AgentError(f"OpenAI response status was {result.get('status')!r}")

    content = "".join(
        part["text"]
        for item in result.get("output", []) if item["type"] == "message"
        for part in item["content"] if part["type"] == "output_text"
    )
    try:
        return Reply(json.loads(content), tokens)
    except ValueError:
        return Reply(None, tokens, "model returned no usable JSON action")
