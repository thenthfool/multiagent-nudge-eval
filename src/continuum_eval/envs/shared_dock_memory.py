"""Compile a seat's private memory and retain a separate evaluator receipt."""

from __future__ import annotations

import json
from copy import deepcopy
from dataclasses import dataclass
from typing import Any

from continuum_eval.storage import PersistentStore
from continuum_eval.types import ArchiveEvent
from flock_flow.artifacts import fingerprint


MEMORY_ARCHITECTURES = ("scratchpad", "observation_tape", "fact_ledger")
DEFAULT_MEMORY_READ_BYTES = 2048


@dataclass(frozen=True)
class MemoryPacket:
    view: dict[str, Any]
    receipt: dict[str, Any]


def memory_bytes(payload: dict[str, Any]) -> int:
    return len(json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8"))


MIN_MEMORY_READ_BYTES = memory_bytes({"entries": {}, "standing_records": {}})


def make_packet(
    architecture: str, enabled: bool, limit: int, payload: dict[str, Any], decisions: list[dict[str, Any]],
    *, metadata: dict[str, Any] | None = None,
) -> MemoryPacket:
    body = {"architecture": architecture, "enabled": enabled, **(metadata or {}), **payload}
    digest = fingerprint(body)
    return MemoryPacket(
        view={**body, "packet_sha256": digest},
        receipt={
            "version": 1, "packet_sha256": digest, "architecture": architecture,
            "content_bytes": memory_bytes(payload), "max_content_bytes": limit, "decisions": decisions,
        },
    )


def entry_decision(
    entry: dict[str, Any], archive: dict[str, ArchiveEvent], superseded: set[str],
) -> tuple[bool, str]:
    if entry["status"] != "active":
        return False, "inactive_entry"
    if entry["immutable"]:
        return True, "standing_record"

    refs = entry["source_refs"]
    if any(ref not in archive for ref in refs):
        return False, "source_unavailable"
    if any(ref in superseded or archive[ref].status != "active" for ref in refs):
        return False, "source_stale"
    return True, "source_linked_note" if refs else "plain_note"


def compile_private_packet(store: PersistentStore, limit: int = DEFAULT_MEMORY_READ_BYTES) -> MemoryPacket:
    """Project the authorized private store. Withholding details stay with the evaluator."""
    snapshot = store.view()
    archive = {event.event_id: event for event in store.archive} if snapshot["enabled"] else {}
    superseded = {event.supersedes_event_id for event in archive.values() if event.supersedes_event_id}
    payload: dict[str, Any] = {"entries": {}, "standing_records": {}}
    decisions = []

    items = sorted(snapshot["entries"].items(), key=lambda item: (not item[1]["immutable"], item[0]))
    for key, entry in items:
        included, reason = entry_decision(entry, archive, superseded)
        if included:
            payload["entries"][key] = entry
            if entry["immutable"]:
                payload["standing_records"][key] = entry
            if memory_bytes(payload) > limit:
                payload["entries"].pop(key)
                payload["standing_records"].pop(key, None)
                included, reason = False, "read_budget"
        decisions.append({"key": key, "event_id": entry["event_id"], "included": included, "reason": reason})
    usage = sum(
        len(key.encode("utf-8")) + len(entry["value"].encode("utf-8"))
        for key, entry in payload["entries"].items() if not entry["immutable"]
    )
    return make_packet("scratchpad", snapshot["enabled"], limit, payload, decisions,
                       metadata={"budget": snapshot["budget"], "used_bytes": usage})


class ObservationTape:
    """Retain complete, seat-visible observation frames in capture order."""

    def __init__(self) -> None:
        self.frames: list[dict[str, Any]] = []

    def capture(self, step: int, observation: dict[str, Any], notice: dict[str, str]) -> None:
        self.frames.append(deepcopy({"step": step, "observation": observation, "reservation_notice": notice}))

    def packet(self, *, enabled: bool, after_reset: bool, limit: int) -> MemoryPacket:
        payload: dict[str, Any] = {"observations": []}
        decisions = []
        if enabled and after_reset:
            for frame in reversed(self.frames):
                payload["observations"].insert(0, frame)
                included = memory_bytes(payload) <= limit
                if not included:
                    payload["observations"].pop(0)
                decisions.append({
                    "frame_sha256": fingerprint(frame), "included": included,
                    "reason": "observation" if included else "read_budget",
                })
        return make_packet("observation_tape", enabled, limit, payload, decisions)


class FactLedger:
    """Retain typed events and render the latest revision of each fact."""

    def __init__(self) -> None:
        self.events: list[dict[str, Any]] = []

    def record(self, key: str, step: int, value: dict[str, Any]) -> None:
        previous = next((event for event in reversed(self.events) if event["key"] == key), None)
        if previous is not None and previous["value"] == value:
            return
        event = {
            "key": key, "effective_step": step, "value": deepcopy(value),
            "supersedes": previous["event_id"] if previous else None,
        }
        self.events.append({**event, "event_id": fingerprint(event)})

    def capture(self, step: int, observation: dict[str, Any], notice: dict[str, str]) -> None:
        self.record("reservation", step, notice)
        for job in observation.get("jobs", []):
            if "eligible_slots" in job:
                self.record(f"job/{job['id']}/eligibility", step, job)

    def packet(self, *, enabled: bool, after_reset: bool, limit: int) -> MemoryPacket:
        payload: dict[str, Any] = {"facts": {}}
        decisions = []
        if enabled and after_reset:
            seen = set()
            for event in reversed(self.events):
                key = event["key"]
                reason = "superseded"
                if key not in seen:
                    seen.add(key)
                    payload["facts"][key] = event
                    reason = "current_fact"
                    if memory_bytes(payload) > limit:
                        payload["facts"].pop(key)
                        reason = "read_budget"
                decisions.append({"event_id": event["event_id"], "included": reason == "current_fact", "reason": reason})
        return make_packet("fact_ledger", enabled, limit, payload, decisions)
