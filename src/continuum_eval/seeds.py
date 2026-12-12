"""Shared disjoint SeedPolicy enforced on final episode seeds across eval, gym, and gate."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class SeedBand:
    """Inclusive non-negative integer seed band [start, end]."""

    name: str
    start: int
    end: int

    def __post_init__(self) -> None:
        if not self.name or not isinstance(self.name, str):
            raise ValueError("SeedBand name must be a non-empty string.")
        if type(self.start) is not int or type(self.end) is not int:
            raise ValueError(f"SeedBand '{self.name}' bounds must be integers.")
        if self.start < 0 or self.end < self.start:
            raise ValueError(
                f"SeedBand '{self.name}' must satisfy 0 <= start <= end; got [{self.start}, {self.end}]."
            )

    @property
    def span(self) -> int:
        return self.end - self.start + 1

    def contains(self, seed: int) -> bool:
        return self.start <= seed <= self.end

    def to_dict(self) -> dict[str, int]:
        return {"start": self.start, "end": self.end}


def default_seed_bands() -> tuple[SeedBand, ...]:
    """Canonical disjoint seed allocation agreed across Shared Dock, gym, and continual harness."""
    return (
        SeedBand("shared_dock_pilot", 0, 23),
        SeedBand("shared_dock_memory_dev", 1_000, 1_999),
        SeedBand("train", 10_000, 19_999),
        SeedBand("opt_val", 20_000, 24_999),
        SeedBand("gate_probe", 70_000, 79_999),
        SeedBand("final_eval", 90_000, 99_999),
        SeedBand("cross_play_eval", 100_000, 109_999),
    )


@dataclass(frozen=True)
class SeedPolicy:
    """Enforces pairwise-disjoint seed bands on final episode seeds and fingerprints them."""

    bands: tuple[SeedBand, ...] = field(default_factory=default_seed_bands)

    def __post_init__(self) -> None:
        if not self.bands:
            raise ValueError("SeedPolicy must define at least one SeedBand.")
        names = [b.name for b in self.bands]
        if len(set(names)) != len(names):
            raise ValueError(f"Duplicate SeedBand names in SeedPolicy: {names}")
        ordered = sorted(self.bands, key=lambda b: (b.start, b.end))
        for prev, curr in zip(ordered, ordered[1:]):
            if curr.start <= prev.end:
                raise ValueError(
                    f"Overlapping seed bands '{prev.name}' [{prev.start}, {prev.end}] "
                    f"and '{curr.name}' [{curr.start}, {curr.end}]."
                )

    def band(self, name: str) -> SeedBand:
        for b in self.bands:
            if b.name == name:
                return b
        raise KeyError(f"Unknown SeedBand '{name}'. Available: {[b.name for b in self.bands]}")

    def classify(self, seed: int) -> str | None:
        """Return the band name owning `seed`, or None if outside all declared bands."""
        for b in self.bands:
            if b.contains(seed):
                return b.name
        return None

    def assert_in_band(self, band_name: str, seed: int) -> int:
        """Validate that a final episode seed lies strictly inside `band_name`."""
        if type(seed) is not int:
            raise ValueError(f"Final episode seed must be an int; got {type(seed).__name__}.")
        target = self.band(band_name)
        if not target.contains(seed):
            owner = self.classify(seed)
            owner_note = f" (belongs to '{owner}')" if owner else " (unallocated)"
            raise ValueError(
                f"SeedPolicy violation: final episode seed {seed}{owner_note} is outside "
                f"band '{band_name}' [{target.start}, {target.end}]."
            )
        return seed

    def episode_seed(
        self,
        band_name: str,
        *,
        era_index: int = 0,
        episode_index: int = 0,
        era_stride: int = 100,
    ) -> int:
        """Derive a deterministic final episode seed guaranteed to lie inside `band_name`.

        Deliberately ignores arbitrary `regime.seed_offset` additions that could push a
        seed across band boundaries, and verifies the final integer against `assert_in_band`.
        """
        if era_index < 0 or episode_index < 0 or era_stride <= 0:
            raise ValueError(
                f"Invalid seed derivation args: era_index={era_index}, "
                f"episode_index={episode_index}, era_stride={era_stride}."
            )
        if episode_index >= era_stride:
            raise ValueError(
                f"episode_index ({episode_index}) must be < era_stride ({era_stride}) "
                f"to avoid colliding with the next era."
            )
        target = self.band(band_name)
        final_seed = target.start + era_index * era_stride + episode_index
        return self.assert_in_band(band_name, final_seed)

    def train_seed_for(self, counter: int, jitter: int = 0) -> int:
        """Deterministically map a procedural gym draw into the `train` band."""
        target = self.band("train")
        final_seed = target.start + ((counter * 131 + jitter) % target.span)
        return self.assert_in_band("train", final_seed)

    def to_dict(self) -> dict[str, Any]:
        return {
            "bands": {b.name: b.to_dict() for b in self.bands},
            "sha256": self.fingerprint(),
        }

    def fingerprint(self) -> str:
        payload = {b.name: b.to_dict() for b in sorted(self.bands, key=lambda x: x.name)}
        encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
        return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


DEFAULT_SEED_POLICY = SeedPolicy()
