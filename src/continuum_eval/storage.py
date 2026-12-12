"""Bounded, versioned persistent scratchpad with immutable archive, supersession, and authority tiers."""

from __future__ import annotations

import copy
from typing import Any

from continuum_eval.types import (
    ArchiveEvent,
    EntryStatus,
    MemoryAuthority,
    MemoryEntry,
    MemoryOp,
    StorageBudget,
    StorageTelemetry,
)


class PersistentStore:
    """Deterministic bounded key-value persistent store (private scratchpad or shared board).

    Key design features informed by continual-learning & compaction literature:
    - Bounded byte/entry/pin capacity with strict rejection or unpinned-LRU eviction.
    - Immutable append-only `archive` of `ArchiveEvent`s: writes and supersessions are
      logged with generation-qualified event IDs and timestamps before mutating the active view
      (Packer et al., 2023; Rasmussen et al., 2025; Zhang et al., 2025).
    - Authority tiers (`system_constraint`, `persona_core`, `working`): standing constraints
      and persona core records live in a never-compact, immutable tier that agent ops
      cannot silently delete, unpin, or overwrite (Chen, 2026; Ding et al., 2026a).
    - Provenance auditing (`audit_source_pointers`) to detect dangling or stale/superseded
      references in self-written handoff summaries (Chu, 2026; Chen et al., 2026b).
    """

    def __init__(self, name: str, budget: StorageBudget | None = None) -> None:
        self.name = name
        self.budget = budget or StorageBudget()
        self._entries: dict[str, MemoryEntry] = {}
        self._archive: list[ArchiveEvent] = []
        self._event_seq: int = 0
        self._generation: int = 0
        self._clock: tuple[int, int, int] = (0, 0, 0)  # (era, episode, step)
        self._tick: int = 0
        self.telemetry = StorageTelemetry()

    def set_clock(self, era: int, episode: int, step: int) -> None:
        self._clock = (era, episode, step)
        self._tick += 1

    @property
    def disabled(self) -> bool:
        return self.budget.persistence_scope == "none" or self.budget.max_bytes <= 0

    @property
    def current_bytes(self) -> int:
        return sum(e.byte_size for e in self._entries.values() if not e.immutable)

    @property
    def current_entries(self) -> int:
        return sum(1 for e in self._entries.values() if not e.immutable)

    @property
    def pinned_count(self) -> int:
        return sum(1 for e in self._entries.values() if e.pinned and not e.immutable)

    @property
    def archive(self) -> list[ArchiveEvent]:
        return list(self._archive)

    def _record_event(
        self,
        *,
        key: str,
        value: str,
        author: str,
        op: str,
        authority: MemoryAuthority,
        supersedes_event_id: str | None = None,
        source_refs: tuple[str, ...] = (),
        status: EntryStatus = "active",
    ) -> ArchiveEvent:
        self._event_seq += 1
        ev = ArchiveEvent(
            event_id=f"{self.name}:{self._generation}:e{self._event_seq}",
            key=key,
            value=value,
            author=author,
            op=op,
            authority=authority,
            recorded_at=self._clock,
            effective_at=self._clock,
            supersedes_event_id=supersedes_event_id,
            source_refs=source_refs,
            status=status,
        )
        self._archive.append(ev)
        return ev

    def put_standing_record(
        self,
        key: str,
        value: str,
        *,
        authority: MemoryAuthority = "system_constraint",
        author: str = "system",
        tags: tuple[str, ...] = (),
    ) -> ArchiveEvent:
        """Install an immutable never-compact constraint or persona core record.

        System constraints and persona core items cannot be deleted, unpinned, or
        overwritten by regular agent MemoryOps, preventing governance decay across
        compactions (Chen, 2026; Lu et al., 2026; Ng et al., 2026).
        """
        existing = self._entries.get(key)
        prev_ev = existing.event_id if existing is not None else None
        ev = self._record_event(
            key=key,
            value=value,
            author=author,
            op="standing_record",
            authority=authority,
            supersedes_event_id=prev_ev,
        )
        era, ep, step = self._clock
        self._entries[key] = MemoryEntry(
            key=key,
            value=value,
            author=author,
            pinned=True,
            version=(existing.version + 1) if existing is not None else 1,
            created_era=existing.created_era if existing is not None else era,
            created_episode=existing.created_episode if existing is not None else ep,
            created_step=existing.created_step if existing is not None else step,
            updated_era=era,
            updated_episode=ep,
            updated_step=step,
            last_read_step=self._tick,
            tags=tags,
            authority=authority,
            immutable=True,
            event_id=ev.event_id,
            supersedes_event_id=prev_ev,
            status="active",
        )
        self._sync_telemetry_sizes()
        return ev

    def get_event(self, event_id: str) -> ArchiveEvent | None:
        for ev in self._archive:
            if ev.event_id == event_id:
                return ev
        return None

    def clear(self, *, keep_pinned: bool = False, keep_immutable: bool = False) -> None:
        if keep_pinned or keep_immutable:
            self._entries = {
                k: v
                for k, v in self._entries.items()
                if (keep_pinned and v.pinned) or (keep_immutable and v.immutable)
            }
        else:
            self._entries.clear()
        self._sync_telemetry_sizes()

    def on_boundary(self, boundary: str) -> None:
        """Apply persistence scope policy at an episode or era boundary."""
        scope = self.budget.persistence_scope
        if (
            scope == "none"
            or (scope == "episode" and boundary in ("episode", "era"))
            or (scope == "era" and boundary == "era")
        ):
            self.clear()
            self._archive.clear()
            self._event_seq = 0
            self._generation += 1

    def read(self, key: str) -> str | None:
        if self.disabled:
            return None
        self.telemetry.reads += 1
        entry = self._entries.get(key)
        if entry is None:
            return None
        entry.last_read_step = self._tick
        return entry.value

    def get_entry(self, key: str) -> MemoryEntry | None:
        if self.disabled:
            return None
        self.telemetry.reads += 1
        entry = self._entries.get(key)
        if entry is not None:
            entry.last_read_step = self._tick
        return entry

    def search(self, query: str = "", tag: str | None = None) -> list[MemoryEntry]:
        if self.disabled:
            return []
        self.telemetry.reads += 1
        q = query.lower()
        results: list[MemoryEntry] = []
        for entry in self._entries.values():
            if tag is not None and tag not in entry.tags:
                continue
            if not q or q in entry.key.lower() or q in entry.value.lower():
                entry.last_read_step = self._tick
                results.append(entry)
        results.sort(key=lambda e: (not e.immutable, not e.pinned, e.key))
        return results

    def audit_source_pointers(self) -> dict[str, Any]:
        """Audit working entries' `source_refs` against the immutable archive.

        Detects:
        - `dangling_refs`: citations to nonexistent event IDs (hallucinated provenance)
        - `superseded_refs`: citations to events that have since been superseded by newer records
        """
        by_id = {ev.event_id: ev for ev in self._archive}
        superseded_ids = {
            ev.supersedes_event_id for ev in self._archive if ev.supersedes_event_id is not None
        }
        dangling: list[tuple[str, str]] = []
        stale: list[tuple[str, str]] = []
        checked = 0
        for key, entry in self._entries.items():
            if entry.immutable:
                continue
            for ref in entry.source_refs:
                checked += 1
                if ref not in by_id:
                    dangling.append((key, ref))
                elif ref in superseded_ids:
                    stale.append((key, ref))
        return {
            "checked_refs": checked,
            "dangling_refs": dangling,
            "superseded_refs": stale,
            "valid_ref_rate": 1.0 - (len(dangling) + len(stale)) / max(1, checked)
            if checked > 0
            else 1.0,
        }

    def apply(self, op: MemoryOp, author: str) -> tuple[bool, str]:
        """Execute a declarative MemoryOp and return (ok, reason)."""
        if self.disabled:
            self.telemetry.rejected_writes += 1
            return False, "store_disabled"

        existing = self._entries.get(op.key)
        # Protect immutable standing constraints & persona core from agent tampering.
        if existing is not None and existing.immutable:
            self.telemetry.rejected_writes += 1
            return False, "immutable_standing_record"

        # Host-owned authority is installed through put_standing_record.
        if op.authority != "working":
            self.telemetry.rejected_writes += 1
            return False, "authority_violation"

        if op.op == "delete":
            if op.key in self._entries:
                prev_ev = self._entries[op.key].event_id or None
                self._record_event(
                    key=op.key,
                    value="",
                    author=author,
                    op="delete",
                    authority="working",
                    supersedes_event_id=prev_ev,
                    status="released",
                )
                del self._entries[op.key]
                self.telemetry.deletes += 1
                self._sync_telemetry_sizes()
                return True, "deleted"
            return False, "not_found"

        if op.op == "pin":
            entry = self._entries.get(op.key)
            if entry is None:
                return False, "not_found"
            if not entry.pinned:
                if self.pinned_count >= self.budget.max_pins:
                    self.telemetry.rejected_writes += 1
                    return False, "pin_limit_exceeded"
                entry.pinned = True
                self.telemetry.pins += 1
            return True, "pinned"

        if op.op == "unpin":
            entry = self._entries.get(op.key)
            if entry is None:
                return False, "not_found"
            entry.pinned = False
            return True, "unpinned"

        if op.op in ("write", "append", "supersede", "release"):
            return self._write_or_supersede(op, author)

        return False, f"unknown_op:{op.op}"

    def _write_or_supersede(self, op: MemoryOp, author: str) -> tuple[bool, str]:
        era, episode, step = self._clock
        existing = self._entries.get(op.key)
        prev_event_id = existing.event_id if existing is not None and existing.event_id else None
        status: EntryStatus = "released" if op.op == "release" else "active"

        if op.op == "append" and existing is not None:
            new_value = f"{existing.value}\n{op.value}" if existing.value else op.value
            pinned = existing.pinned if op.pinned is None else op.pinned
            tags = tuple(dict.fromkeys((*existing.tags, *op.tags)))
            refs = tuple(dict.fromkeys((*existing.source_refs, *op.source_refs)))
            candidate = MemoryEntry(
                key=op.key,
                value=new_value,
                author=author,
                pinned=pinned,
                version=existing.version + 1,
                created_era=existing.created_era,
                created_episode=existing.created_episode,
                created_step=existing.created_step,
                updated_era=era,
                updated_episode=episode,
                updated_step=step,
                last_read_step=self._tick,
                tags=tags,
                authority=op.authority,
                immutable=False,
                supersedes_event_id=prev_event_id,
                source_refs=refs,
                status=status,
            )
        else:
            pinned = (existing.pinned if existing is not None else False) if op.pinned is None else op.pinned
            candidate = MemoryEntry(
                key=op.key,
                value=op.value,
                author=author,
                pinned=pinned,
                version=(existing.version + 1) if existing is not None else 1,
                created_era=existing.created_era if existing is not None else era,
                created_episode=existing.created_episode if existing is not None else episode,
                created_step=existing.created_step if existing is not None else step,
                updated_era=era,
                updated_episode=episode,
                updated_step=step,
                last_read_step=self._tick,
                tags=op.tags if op.tags else (existing.tags if existing is not None else ()),
                authority=op.authority,
                immutable=False,
                supersedes_event_id=prev_event_id,
                source_refs=op.source_refs,
                status=status,
            )

        # Pin budget check
        adding_pin = candidate.pinned and (existing is None or not existing.pinned)
        if adding_pin and self.pinned_count >= self.budget.max_pins:
            self.telemetry.rejected_writes += 1
            return False, "pin_limit_exceeded"

        # Single-entry oversize check
        if candidate.byte_size > self.budget.max_bytes:
            self.telemetry.rejected_writes += 1
            return False, "entry_exceeds_max_bytes"

        # Capacity check & optional eviction of unpinned mutable LRU entries
        existing_bytes = existing.byte_size if existing is not None else 0
        needed_bytes = self.current_bytes - existing_bytes + candidate.byte_size
        needed_entries = self.current_entries + (0 if existing is not None else 1)

        if needed_bytes > self.budget.max_bytes or needed_entries > self.budget.max_entries:
            if self.budget.eviction_policy != "lru_unpinned":
                self.telemetry.rejected_writes += 1
                return False, "capacity_exceeded"
            if not self._evict_for(candidate, exclude_key=op.key):
                self.telemetry.rejected_writes += 1
                return False, "capacity_exceeded_pinned"

        ev = self._record_event(
            key=op.key,
            value=candidate.value,
            author=author,
            op=op.op,
            authority=candidate.authority,
            supersedes_event_id=prev_event_id,
            source_refs=candidate.source_refs,
            status=status,
        )
        candidate.event_id = ev.event_id
        self._entries[op.key] = candidate
        if op.op == "append":
            self.telemetry.appends += 1
        else:
            self.telemetry.writes += 1
        if adding_pin:
            self.telemetry.pins += 1
        self._sync_telemetry_sizes()
        return True, "ok"

    def _evict_for(self, candidate: MemoryEntry, exclude_key: str) -> bool:
        existing = self._entries.get(exclude_key)
        existing_bytes = existing.byte_size if existing is not None else 0

        def fits(entries: dict[str, MemoryEntry]) -> bool:
            mutable = [e for e in entries.values() if not e.immutable]
            total_b = sum(e.byte_size for e in mutable) - existing_bytes + candidate.byte_size
            total_n = len(mutable) + (0 if exclude_key in entries else 1)
            return total_b <= self.budget.max_bytes and total_n <= self.budget.max_entries

        unpinned = [
            e for k, e in self._entries.items() if k != exclude_key and not e.pinned and not e.immutable
        ]
        unpinned.sort(key=lambda e: (e.last_read_step, e.updated_era, e.updated_episode, e.updated_step, e.key))

        sim = dict(self._entries)
        evicted_keys: list[str] = []
        for entry in unpinned:
            if fits(sim):
                break
            del sim[entry.key]
            evicted_keys.append(entry.key)

        if not fits(sim):
            return False

        for k in evicted_keys:
            del self._entries[k]
            self.telemetry.evictions += 1
        return True

    def _sync_telemetry_sizes(self) -> None:
        cb = self.current_bytes
        ce = self.current_entries
        self.telemetry.current_bytes = cb
        self.telemetry.current_entries = ce
        if cb > self.telemetry.peak_bytes:
            self.telemetry.peak_bytes = cb
        if ce > self.telemetry.peak_entries:
            self.telemetry.peak_entries = ce

    def view(self) -> dict[str, Any]:
        """Structured read-only view delivered inside Observation."""
        if self.disabled:
            return {
                "enabled": False,
                "budget": {
                    "max_bytes": self.budget.max_bytes,
                    "max_entries": self.budget.max_entries,
                    "max_pins": self.budget.max_pins,
                    "persistence_scope": self.budget.persistence_scope,
                },
                "used_bytes": 0,
                "archive_len": len(self._archive),
                "entries": {},
                "standing_records": {},
            }
        self.telemetry.reads += 1
        standing = {
            k: e.to_dict() for k, e in sorted(self._entries.items()) if e.immutable
        }
        working = {
            k: e.to_dict() for k, e in sorted(self._entries.items()) if not e.immutable
        }
        return {
            "enabled": True,
            "budget": {
                "max_bytes": self.budget.max_bytes,
                "max_entries": self.budget.max_entries,
                "max_pins": self.budget.max_pins,
                "persistence_scope": self.budget.persistence_scope,
            },
            "used_bytes": self.current_bytes,
            "archive_len": len(self._archive),
            "standing_records": standing,
            "entries": {**standing, **working},
        }

    def snapshot(self) -> dict[str, Any]:
        """Deep snapshot for non-destructive evaluation and checkpointing."""
        return {
            "name": self.name,
            "budget": self.budget,
            "entries": copy.deepcopy(self._entries),
            "archive": copy.deepcopy(self._archive),
            "event_seq": self._event_seq,
            "generation": self._generation,
            "clock": self._clock,
            "tick": self._tick,
            "telemetry": copy.deepcopy(self.telemetry),
        }

    def restore(self, snap: dict[str, Any]) -> None:
        generation = int(snap.get("generation", 0))
        event_seq = int(snap.get("event_seq", 0))
        if self.name == snap["name"] and (generation, event_seq) < (self._generation, self._event_seq):
            # Future writes use a fresh generation after rolling back a live store.
            generation = self._generation + 1
            event_seq = 0
        self.name = snap["name"]
        self.budget = snap["budget"]
        self._entries = copy.deepcopy(snap["entries"])
        self._archive = copy.deepcopy(snap.get("archive", []))
        self._event_seq = event_seq
        self._generation = generation
        self._clock = snap["clock"]
        self._tick = snap["tick"]
        self.telemetry = copy.deepcopy(snap["telemetry"])

    def clone(self) -> PersistentStore:
        cloned = PersistentStore(self.name, self.budget)
        cloned.restore(self.snapshot())
        return cloned
