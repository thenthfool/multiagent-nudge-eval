"""Bounded, versioned persistent scratchpad and shared workspace storage."""

from __future__ import annotations

import copy
from typing import Any

from continuum_eval.types import MemoryEntry, MemoryOp, StorageBudget, StorageTelemetry


class PersistentStore:
    """Deterministic bounded key-value persistent store (private scratchpad or shared board).

    Supports capacity enforcement (bytes, entries, pins), explicit pinning,
    LRU eviction of unpinned items (or strict rejection), full provenance,
    and clean snapshot/restore for leak-free evaluation probes.
    """

    def __init__(self, name: str, budget: StorageBudget | None = None) -> None:
        self.name = name
        self.budget = budget or StorageBudget()
        self._entries: dict[str, MemoryEntry] = {}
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
        return sum(e.byte_size for e in self._entries.values())

    @property
    def current_entries(self) -> int:
        return len(self._entries)

    @property
    def pinned_count(self) -> int:
        return sum(1 for e in self._entries.values() if e.pinned)

    def clear(self, *, keep_pinned: bool = False) -> None:
        if keep_pinned:
            self._entries = {k: v for k, v in self._entries.items() if v.pinned}
        else:
            self._entries.clear()
        self._sync_telemetry_sizes()

    def on_boundary(self, boundary: str) -> None:
        """Apply persistence scope policy at an episode or era boundary."""
        scope = self.budget.persistence_scope
        if scope == "none":
            self.clear()
        elif scope == "episode" and boundary in ("episode", "era"):
            self.clear()
        elif scope == "era" and boundary == "era":
            self.clear()
        # scope == "lifetime": survives across resets, episodes, and eras.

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
        results.sort(key=lambda e: (not e.pinned, e.key))
        return results

    def apply(self, op: MemoryOp, author: str) -> tuple[bool, str]:
        """Execute a declarative MemoryOp and return (ok, reason)."""
        if self.disabled:
            self.telemetry.rejected_writes += 1
            return False, "store_disabled"

        if op.op == "delete":
            if op.key in self._entries:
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

        if op.op in ("write", "append"):
            return self._write_or_append(op, author)

        return False, f"unknown_op:{op.op}"

    def _write_or_append(self, op: MemoryOp, author: str) -> tuple[bool, str]:
        era, episode, step = self._clock
        existing = self._entries.get(op.key)
        if op.op == "append" and existing is not None:
            new_value = f"{existing.value}\n{op.value}" if existing.value else op.value
            pinned = existing.pinned if op.pinned is None else op.pinned
            tags = tuple(dict.fromkeys((*existing.tags, *op.tags)))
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

        # Check capacity and optionally evict unpinned LRU entries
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
            total_b = sum(e.byte_size for e in entries.values()) - existing_bytes + candidate.byte_size
            total_n = len(entries) + (0 if exclude_key in entries else 1)
            return total_b <= self.budget.max_bytes and total_n <= self.budget.max_entries

        unpinned = [
            e for k, e in self._entries.items() if k != exclude_key and not e.pinned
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
                "entries": {},
            }
        self.telemetry.reads += 1
        return {
            "enabled": True,
            "budget": {
                "max_bytes": self.budget.max_bytes,
                "max_entries": self.budget.max_entries,
                "max_pins": self.budget.max_pins,
                "persistence_scope": self.budget.persistence_scope,
            },
            "used_bytes": self.current_bytes,
            "entries": {k: e.to_dict() for k, e in sorted(self._entries.items())},
        }

    def snapshot(self) -> dict[str, Any]:
        """Deep snapshot for non-destructive evaluation and checkpointing."""
        return {
            "name": self.name,
            "budget": self.budget,
            "entries": copy.deepcopy(self._entries),
            "clock": self._clock,
            "tick": self._tick,
            "telemetry": copy.deepcopy(self.telemetry),
        }

    def restore(self, snap: dict[str, Any]) -> None:
        self.name = snap["name"]
        self.budget = snap["budget"]
        self._entries = copy.deepcopy(snap["entries"])
        self._clock = snap["clock"]
        self._tick = snap["tick"]
        self.telemetry = copy.deepcopy(snap["telemetry"])

    def clone(self) -> PersistentStore:
        cloned = PersistentStore(self.name, self.budget)
        cloned.restore(self.snapshot())
        return cloned
