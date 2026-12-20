"""Independent deterministic PCG64 random streams for controlled reproducibility."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any
import numpy as np


STREAM_DOMAINS: tuple[tuple[str, int], ...] = (
    ("terrain", 101),
    ("genome", 202),
    ("spawn", 303),
    ("neural", 404),
    ("mutation", 505),
    ("environment", 606),
    ("behavior", 707),
    ("morphology", 808),
    ("communication", 1010),
)


@dataclass
class RandomStreams:
    """Isolated deterministic RNG streams preventing cross-feature RNG contamination."""

    seed: int
    terrain: np.random.Generator
    genome: np.random.Generator
    spawn: np.random.Generator
    neural: np.random.Generator
    mutation: np.random.Generator
    environment: np.random.Generator
    behavior: np.random.Generator
    morphology: np.random.Generator
    communication: np.random.Generator

    @classmethod
    def from_seed(cls, seed: int) -> "RandomStreams":
        """Create independent PCG64 generators for every simulation subsystem."""
        kwargs: dict[str, Any] = {"seed": int(seed)}
        for name, domain_id in STREAM_DOMAINS:
            ss = np.random.SeedSequence([int(seed), domain_id])
            kwargs[name] = np.random.Generator(np.random.PCG64(ss))
        return cls(**kwargs)

    def stream_seeds_manifest(self) -> dict[str, list[int]]:
        """Record the seed sequence inputs used to initialize every stream."""
        return {name: [int(self.seed), domain_id] for name, domain_id in STREAM_DOMAINS}

    def export_states(self) -> dict[str, dict[str, Any]]:
        """Serialize every PCG64 bit-generator state."""
        return {name: getattr(self, name).bit_generator.state for name, _ in STREAM_DOMAINS}

    def restore_states(self, states: dict[str, dict[str, Any]]) -> None:
        """Restore all PCG64 bit-generator states from serialized dictionary."""
        for name, _ in STREAM_DOMAINS:
            if name not in states:
                raise KeyError(f"Missing RNG stream state '{name}'")
            getattr(self, name).bit_generator.state = states[name]
