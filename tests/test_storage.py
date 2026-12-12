"""Tests for bounded PersistentStore (scratchpad & shared board)."""

from continuum_eval.storage import PersistentStore
from continuum_eval.types import MemoryOp, StorageBudget


def test_strict_reject_capacity_and_pins() -> None:
    store = PersistentStore(
        "priv",
        StorageBudget(
            max_bytes=40,
            max_entries=3,
            max_pins=1,
            eviction_policy="reject",
            persistence_scope="lifetime",
        ),
    )
    ok, _ = store.apply(MemoryOp("private", "write", "k1", "1234567890", pinned=True), "a0")
    assert ok
    # Second pin rejected
    ok2, reason2 = store.apply(MemoryOp("private", "write", "k2", "abcd", pinned=True), "a0")
    assert not ok2 and reason2 == "pin_limit_exceeded"
    # Unpinned write succeeds
    ok3, _ = store.apply(MemoryOp("private", "write", "k2", "1234567890"), "a0")
    assert ok3
    # Oversize write rejected under strict policy
    ok4, reason4 = store.apply(MemoryOp("private", "write", "k3", "x" * 30), "a0")
    assert not ok4 and reason4 == "capacity_exceeded"
    assert store.telemetry.rejected_writes == 2


def test_lru_eviction_protects_pinned_entries() -> None:
    store = PersistentStore(
        "priv",
        StorageBudget(
            max_bytes=30,
            max_entries=2,
            max_pins=1,
            eviction_policy="lru_unpinned",
            persistence_scope="lifetime",
        ),
    )
    store.set_clock(0, 0, 1)
    assert store.apply(MemoryOp("private", "write", "pin", "keepme", pinned=True), "a0")[0]
    store.set_clock(0, 0, 2)
    assert store.apply(MemoryOp("private", "write", "old", "12345"), "a0")[0]
    store.set_clock(0, 0, 3)
    assert store.apply(MemoryOp("private", "write", "new", "abcde"), "a0")[0]

    assert store.read("pin") == "keepme"
    assert store.read("old") is None
    assert store.read("new") == "abcde"
    assert store.telemetry.evictions == 1


def test_persistence_scopes_and_snapshot_isolation() -> None:
    ep_store = PersistentStore("ep", StorageBudget(persistence_scope="episode"))
    era_store = PersistentStore("era", StorageBudget(persistence_scope="era"))
    life_store = PersistentStore("life", StorageBudget(persistence_scope="lifetime"))

    for st in (ep_store, era_store, life_store):
        assert st.apply(MemoryOp("private", "write", "k", "v"), "a0")[0]

    snap = life_store.snapshot()
    life_store.apply(MemoryOp("private", "write", "k", "mutated"), "a0")
    life_store.restore(snap)
    assert life_store.read("k") == "v"

    ep_store.on_boundary("episode")
    era_store.on_boundary("episode")
    life_store.on_boundary("episode")
    assert ep_store.read("k") is None
    assert era_store.read("k") == "v"
    assert life_store.read("k") == "v"

    era_store.on_boundary("era")
    life_store.on_boundary("era")
    assert era_store.read("k") is None
    assert life_store.read("k") == "v"


def test_archive_refs_survive_snapshots_without_rebinding_to_new_events() -> None:
    store = PersistentStore("priv_A", StorageBudget(persistence_scope="episode"))
    first = store.put_standing_record("slot", "tentative")
    before_reset = store.snapshot()
    assert first.event_id == "priv_A:0:e1"

    store.on_boundary("episode")
    second = store.put_standing_record("slot", "revoked")
    assert second.event_id == "priv_A:1:e1"
    assert store.get_event(first.event_id) is None
    assert store.clone().get_event(second.event_id) == second

    peer = PersistentStore("priv_B")
    peer.put_standing_record("slot", "peer observation")
    assert peer.get_event(second.event_id) is None

    store.restore(before_reset)
    third = store.put_standing_record("slot", "corrected")
    assert third.event_id == "priv_A:2:e1"
    assert third.supersedes_event_id == first.event_id
    assert store.get_event(first.event_id) == first
    assert store.get_event(second.event_id) is None
    assert store.apply(MemoryOp("private", "write", "claim", "core", authority="persona_core"), "A") == (
        False, "authority_violation",
    )
