"""Immutable PolicyRef pinning and crash-safe CheckpointLedger for gated continual updates."""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def canonical_sha256(payload: Any) -> str:
    """Deterministic SHA-256 fingerprint of a JSON-serializable object."""
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def hash_artifact_dir(directory: str | Path) -> str:
    """Compute a deterministic SHA-256 digest over all regular files in an artifact directory."""
    root = Path(directory)
    if not root.is_dir():
        raise FileNotFoundError(f"Adapter artifact directory does not exist: {root}")
    files = sorted(p for p in root.rglob("*") if p.is_file())
    if not files:
        raise ValueError(f"Adapter artifact directory is empty: {root}")
    h = hashlib.sha256()
    for file_path in files:
        rel = file_path.relative_to(root).as_posix().encode("utf-8")
        data = file_path.read_bytes()
        h.update(rel)
        h.update(b"\x00")
        h.update(str(len(data)).encode("ascii"))
        h.update(b"\x00")
        h.update(data)
    return h.hexdigest()


@dataclass(frozen=True)
class PolicyRef:
    """Immutable reference binding a policy to a base model revision and verified adapter artifact."""

    base_model_id: str
    base_revision: str = "unpinned"
    adapter_path: str | None = None
    adapter_sha256: str | None = None
    checkpoint_id: str = "base"
    parent_checkpoint_id: str | None = None

    def __post_init__(self) -> None:
        if not self.base_model_id:
            raise ValueError("PolicyRef.base_model_id must be non-empty.")
        if self.adapter_path is not None and not self.adapter_sha256:
            raise ValueError("PolicyRef with adapter_path must pin adapter_sha256.")
        if self.adapter_path is None and self.adapter_sha256 is not None:
            raise ValueError("PolicyRef without adapter_path cannot set adapter_sha256.")

    @classmethod
    def base(
        cls,
        base_model_id: str,
        *,
        base_revision: str = "unpinned",
        checkpoint_id: str = "base",
    ) -> PolicyRef:
        return cls(
            base_model_id=base_model_id,
            base_revision=base_revision,
            adapter_path=None,
            adapter_sha256=None,
            checkpoint_id=checkpoint_id,
            parent_checkpoint_id=None,
        )

    @classmethod
    def from_adapter_dir(
        cls,
        base_model_id: str,
        adapter_dir: str | Path,
        *,
        base_revision: str = "unpinned",
        checkpoint_id: str,
        parent_checkpoint_id: str | None = None,
    ) -> PolicyRef:
        resolved = str(Path(adapter_dir).resolve())
        digest = hash_artifact_dir(resolved)
        return cls(
            base_model_id=base_model_id,
            base_revision=base_revision,
            adapter_path=resolved,
            adapter_sha256=digest,
            checkpoint_id=checkpoint_id,
            parent_checkpoint_id=parent_checkpoint_id,
        )

    def verify_integrity(self) -> None:
        """Fail closed if the pinned adapter directory is missing or modified."""
        if self.adapter_path is None:
            return
        actual = hash_artifact_dir(self.adapter_path)
        if actual != self.adapter_sha256:
            raise ValueError(
                f"PolicyRef integrity failure for '{self.checkpoint_id}' at {self.adapter_path}: "
                f"expected sha256={self.adapter_sha256}, got {actual}."
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "base_model_id": self.base_model_id,
            "base_revision": self.base_revision,
            "adapter_path": self.adapter_path,
            "adapter_sha256": self.adapter_sha256,
            "checkpoint_id": self.checkpoint_id,
            "parent_checkpoint_id": self.parent_checkpoint_id,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PolicyRef:
        return cls(
            base_model_id=str(data["base_model_id"]),
            base_revision=str(data.get("base_revision", "unpinned")),
            adapter_path=data.get("adapter_path"),
            adapter_sha256=data.get("adapter_sha256"),
            checkpoint_id=str(data.get("checkpoint_id", "base")),
            parent_checkpoint_id=data.get("parent_checkpoint_id"),
        )

    def ref_sha256(self) -> str:
        return canonical_sha256(self.to_dict())


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    encoded = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    with tmp_path.open("w", encoding="utf-8") as fh:
        fh.write(encoded)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp_path, path)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class CheckpointLedger:
    """Crash-safe candidate staging, atomic promotion pointer, and append-only audit log.

    Invariants:
    - Each candidate trains into a fresh immutable directory `candidates/<candidate_id>/`.
    - `active_checkpoint.json` moves ONLY after a gate explicitly accepts the candidate.
    - A crash after training before promotion leaves `active_checkpoint.json` on the incumbent,
      so restarting recovers the latest accepted checkpoint cleanly.
    """

    def __init__(self, work_dir: str | Path) -> None:
        self.work_dir = Path(work_dir)
        self.candidates_dir = self.work_dir / "candidates"
        self.active_path = self.work_dir / "active_checkpoint.json"
        self.audit_path = self.work_dir / "promotion_audit.jsonl"
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self.candidates_dir.mkdir(parents=True, exist_ok=True)

    def _append_audit(self, record: dict[str, Any]) -> None:
        entry = {"timestamp_utc": _utc_now_iso(), **record}
        with self.audit_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, sort_keys=True) + "\n")
            fh.flush()
            os.fsync(fh.fileno())

    def initialize(self, base_ref: PolicyRef) -> PolicyRef:
        """Recover existing accepted checkpoint on restart, or initialize to `base_ref`."""
        if self.active_path.exists():
            active = self.load_active(verify=True)
            return active
        base_ref.verify_integrity()
        _atomic_write_json(self.active_path, base_ref.to_dict())
        self._append_audit(
            {
                "event": "initialized",
                "active_ref": base_ref.to_dict(),
                "active_ref_sha256": base_ref.ref_sha256(),
            }
        )
        return base_ref

    def load_active(self, *, verify: bool = True) -> PolicyRef:
        """Load the currently promoted PolicyRef from `active_checkpoint.json`."""
        if not self.active_path.exists():
            raise FileNotFoundError(f"No active checkpoint file found at {self.active_path}")
        raw = json.loads(self.active_path.read_text(encoding="utf-8"))
        ref = PolicyRef.from_dict(raw)
        if verify:
            ref.verify_integrity()
        return ref

    def next_candidate_id(self, prefix: str = "cand") -> str:
        """Generate a unique, monotonic candidate ID that never collides with prior dirs."""
        idx = 1
        while (self.candidates_dir / f"{prefix}_{idx:04d}").exists():
            idx += 1
        return f"{prefix}_{idx:04d}"

    def allocate_candidate_dir(self, candidate_id: str) -> Path:
        """Allocate a fresh directory for a candidate adapter (never overwrites existing)."""
        target = self.candidates_dir / candidate_id
        if target.exists():
            raise FileExistsError(f"Candidate directory already exists: {target}")
        target.mkdir(parents=True, exist_ok=False)
        return target

    def register_candidate(
        self,
        candidate_id: str,
        candidate_dir: str | Path,
        parent_ref: PolicyRef,
        *,
        replay_manifest: dict[str, Any] | None = None,
    ) -> PolicyRef:
        """Hash a freshly trained candidate directory and stage it without promoting."""
        candidate_ref = PolicyRef.from_adapter_dir(
            base_model_id=parent_ref.base_model_id,
            adapter_dir=candidate_dir,
            base_revision=parent_ref.base_revision,
            checkpoint_id=candidate_id,
            parent_checkpoint_id=parent_ref.checkpoint_id,
        )
        self._append_audit(
            {
                "event": "staged",
                "parent_ref": parent_ref.to_dict(),
                "candidate_ref": candidate_ref.to_dict(),
                "replay_manifest": replay_manifest or {},
            }
        )
        return candidate_ref

    def record_train_failure(
        self,
        candidate_id: str,
        parent_ref: PolicyRef,
        error: str,
        *,
        replay_manifest: dict[str, Any] | None = None,
    ) -> None:
        """Record a failed training attempt while leaving the active incumbent untouched."""
        self._append_audit(
            {
                "event": "train_failed",
                "candidate_id": candidate_id,
                "parent_ref": parent_ref.to_dict(),
                "error": error,
                "replay_manifest": replay_manifest or {},
            }
        )

    def record_promotion_decision(
        self,
        *,
        parent_ref: PolicyRef,
        candidate_ref: PolicyRef,
        decision: dict[str, Any],
        replay_manifest: dict[str, Any] | None = None,
        probe_seeds: list[int] | None = None,
        seed_policy_sha256: str | None = None,
        thresholds: dict[str, Any] | None = None,
    ) -> PolicyRef:
        """Promote `candidate_ref` atomically if accepted; otherwise keep `parent_ref` active."""
        accepted = bool(decision.get("accepted", False))
        if accepted:
            candidate_ref.verify_integrity()
            _atomic_write_json(self.active_path, candidate_ref.to_dict())
            active = candidate_ref
            event_name = "promoted"
        else:
            active = parent_ref
            event_name = "rejected"

        self._append_audit(
            {
                "event": event_name,
                "parent_ref": parent_ref.to_dict(),
                "candidate_ref": candidate_ref.to_dict(),
                "active_ref": active.to_dict(),
                "replay_manifest": replay_manifest or {},
                "probe_seeds": list(probe_seeds or []),
                "seed_policy_sha256": seed_policy_sha256,
                "thresholds": thresholds or {},
                "decision": decision,
            }
        )
        return active

    def load_audit(self) -> list[dict[str, Any]]:
        if not self.audit_path.exists():
            return []
        lines = [ln for ln in self.audit_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        return [json.loads(ln) for ln in lines]
