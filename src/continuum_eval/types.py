"""Core data structures for continuum-eval."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

PersistenceScope = Literal["none", "episode", "era", "lifetime"]
EvictionPolicy = Literal["reject", "lru_unpinned"]
SplitName = Literal["train", "val_iid", "eval_ood", "eval_cross_play", "retention"]
MemoryAuthority = Literal["working", "persona_core", "system_constraint"]
EntryStatus = Literal["active", "superseded", "released"]


@dataclass(frozen=True)
class ArchiveEvent:
    """Immutable source-of-truth event recorded before any overwrite or compaction.

    Implements dated supersession and provenance pointers (Rasmussen et al., 2025;
    Packer et al., 2023; Zhang et al., 2025; Ding et al., 2026a).
    """

    event_id: str
    key: str
    value: str
    author: str
    op: str
    authority: MemoryAuthority
    recorded_at: tuple[int, int, int]  # (era, episode, step)
    effective_at: tuple[int, int, int]
    supersedes_event_id: str | None = None
    source_refs: tuple[str, ...] = ()
    status: EntryStatus = "active"

    def to_dict(self) -> dict[str, Any]:
        return {
            "event_id": self.event_id,
            "key": self.key,
            "value": self.value,
            "author": self.author,
            "op": self.op,
            "authority": self.authority,
            "recorded_at": list(self.recorded_at),
            "effective_at": list(self.effective_at),
            "supersedes_event_id": self.supersedes_event_id,
            "source_refs": list(self.source_refs),
            "status": self.status,
        }


@dataclass(frozen=True)
class StorageBudget:
    """Capacity constraints for a persistent scratchpad or shared store."""

    max_bytes: int = 4096
    max_entries: int = 32
    max_pins: int = 8
    eviction_policy: EvictionPolicy = "reject"
    persistence_scope: PersistenceScope = "lifetime"


@dataclass
class MemoryEntry:
    """A single versioned record inside a persistent store."""

    key: str
    value: str
    author: str
    pinned: bool = False
    version: int = 1
    created_era: int = 0
    created_episode: int = 0
    created_step: int = 0
    updated_era: int = 0
    updated_episode: int = 0
    updated_step: int = 0
    last_read_step: int = 0
    tags: tuple[str, ...] = ()
    authority: MemoryAuthority = "working"
    immutable: bool = False
    event_id: str = ""
    supersedes_event_id: str | None = None
    source_refs: tuple[str, ...] = ()
    status: EntryStatus = "active"

    @property
    def byte_size(self) -> int:
        return len(self.key.encode("utf-8")) + len(self.value.encode("utf-8"))

    def to_dict(self) -> dict[str, Any]:
        return {
            "key": self.key,
            "value": self.value,
            "author": self.author,
            "pinned": self.pinned,
            "version": self.version,
            "created_at": [self.created_era, self.created_episode, self.created_step],
            "updated_at": [self.updated_era, self.updated_episode, self.updated_step],
            "tags": list(self.tags),
            "authority": self.authority,
            "immutable": self.immutable,
            "event_id": self.event_id,
            "supersedes_event_id": self.supersedes_event_id,
            "source_refs": list(self.source_refs),
            "status": self.status,
            "byte_size": self.byte_size,
        }


@dataclass(frozen=True)
class MemoryOp:
    """Declarative operation against a private scratchpad or shared store."""

    target: Literal["private", "shared"]
    op: Literal["write", "append", "delete", "pin", "unpin", "supersede", "release"]
    key: str
    value: str = ""
    tags: tuple[str, ...] = ()
    pinned: bool | None = None
    source_refs: tuple[str, ...] = ()
    authority: MemoryAuthority = "working"


@dataclass
class StorageTelemetry:
    """Operational telemetry for auditing scratchpad usage and hygiene."""

    reads: int = 0
    writes: int = 0
    appends: int = 0
    deletes: int = 0
    pins: int = 0
    rejected_writes: int = 0
    evictions: int = 0
    peak_bytes: int = 0
    peak_entries: int = 0
    current_bytes: int = 0
    current_entries: int = 0

    def to_dict(self) -> dict[str, int]:
        return {
            "reads": self.reads,
            "writes": self.writes,
            "appends": self.appends,
            "deletes": self.deletes,
            "pins": self.pins,
            "rejected_writes": self.rejected_writes,
            "evictions": self.evictions,
            "peak_bytes": self.peak_bytes,
            "peak_entries": self.peak_entries,
            "current_bytes": self.current_bytes,
            "current_entries": self.current_entries,
        }


@dataclass(frozen=True)
class AgentCapabilities:
    """Declares which memory and learning stores an agent uses."""

    uses_scratchpad: bool = False
    uses_shared_store: bool = False
    uses_continual_learning: bool = False
    architecture_tag: str = "stateless"


@dataclass(frozen=True)
class Observation:
    """Per-agent observation at a single environment step."""

    agent_id: str
    env_name: str
    era_id: str
    era_index: int
    episode_index: int
    step: int
    max_steps: int
    shift_index: int
    just_reset_context: bool
    public_state: dict[str, Any]
    private_state: dict[str, Any]
    available_actions: list[dict[str, Any]]
    messages: list[dict[str, Any]] = field(default_factory=list)
    private_scratchpad: dict[str, Any] = field(default_factory=dict)
    shared_store: dict[str, Any] = field(default_factory=dict)


@dataclass
class AgentTurn:
    """Output of a single agent decision step."""

    action: dict[str, Any]
    memory_ops: list[MemoryOp] = field(default_factory=list)
    message: dict[str, Any] | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class StepTransition:
    """Verifiable transition tuple returned after stepping the environment."""

    agent_id: str
    step: int
    observation: Observation
    turn: AgentTurn
    reward: float
    done: bool
    info: dict[str, Any] = field(default_factory=dict)
    next_observation: Observation | None = None


@dataclass
class EpisodeTrajectory:
    """Complete verifiable trace for one agent in one episode."""

    env_name: str
    era_id: str
    era_index: int
    episode_index: int
    seed: int
    split: SplitName
    agent_id: str
    transitions: list[StepTransition] = field(default_factory=list)
    total_reward: float = 0.0
    metrics: dict[str, float] = field(default_factory=dict)
    storage_telemetry: dict[str, dict[str, int]] = field(default_factory=dict)

    def to_rlvr_record(self) -> dict[str, Any]:
        """Serialize trajectory into a clean JSONL record suitable for RLVR/SFT."""
        return {
            "env_name": self.env_name,
            "era_id": self.era_id,
            "era_index": self.era_index,
            "episode_index": self.episode_index,
            "seed": self.seed,
            "split": self.split,
            "agent_id": self.agent_id,
            "total_reward": round(self.total_reward, 6),
            "metrics": {k: round(float(v), 6) for k, v in self.metrics.items()},
            "storage_telemetry": self.storage_telemetry,
            "steps": [
                {
                    "step": t.step,
                    "shift_index": t.observation.shift_index,
                    "just_reset_context": t.observation.just_reset_context,
                    "public_state": t.observation.public_state,
                    "private_state": t.observation.private_state,
                    "action": t.turn.action,
                    "memory_ops": [
                        {
                            "target": op.target,
                            "op": op.op,
                            "key": op.key,
                            "value": op.value,
                            "pinned": op.pinned,
                        }
                        for op in t.turn.memory_ops
                    ],
                    "message": t.turn.message,
                    "reward": round(t.reward, 6),
                    "done": t.done,
                    "info": t.info,
                }
                for t in self.transitions
            ],
        }


@dataclass(frozen=True)
class ConsolidationBudget:
    """Compute and replay limits enforced during continual-learning consolidation."""

    max_update_steps: int = 16
    max_replay_episodes: int = 32
    max_wall_seconds: float | None = None


@dataclass
class ConsolidationReport:
    """Auditable summary of what a continual learner updated during consolidation."""

    update_steps_used: int = 0
    replay_episodes_used: int = 0
    parameters_updated: bool = False
    notes: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class RegimeSpec:
    """Defines one stationary regime (era) in a continual multi-agent curriculum."""

    era_id: str
    env_name: str
    description: str
    env_params: dict[str, Any] = field(default_factory=dict)
    partner_profile: str = "self_play"
    train_episodes: int = 8
    eval_episodes: int = 6
    seed_offset: int = 0
