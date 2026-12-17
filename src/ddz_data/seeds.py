"""Non-overlapping, reproducible seed intervals for scientific experiments.

The new namespace lies in [2**52, 2**53), so JSON/JavaScript can represent
every seed exactly. Each run owns three disjoint 2**30-sized intervals.
Distinct seed IDs prevent accidental reuse, not chance equality of deals.
"""
from dataclasses import dataclass

SCHEME = "ddz-seeds-v2"
LEGACY = "legacy-offset-v1"
BLOCK = 2**30
MAX_RUN = 2**20 - 1
SPLITS = ("train", "development", "holdout")

@dataclass(frozen=True)
class SeedManifest:
    run_seed: int
    scheme: str = SCHEME

    def __post_init__(self):
        if type(self.run_seed) is not int:
            raise ValueError("run_seed must be an integer")
        if self.scheme not in (SCHEME, LEGACY):
            raise ValueError("unknown seed scheme")
        if self.scheme == SCHEME and not 0 <= self.run_seed <= MAX_RUN:
            raise ValueError(f"run_seed must be in [0, {MAX_RUN}]")

    def start(self, split: str, offset: int = 0, count: int = 1) -> int:
        if split not in SPLITS or type(offset) is not int or type(count) is not int:
            raise ValueError("invalid seed interval")
        if offset < 0 or count < 1 or offset + count > BLOCK:
            raise ValueError("seed interval exceeds partition")
        if self.scheme == LEGACY:
            if split == "holdout":
                raise ValueError("legacy scheme has no isolated holdout")
            return self.run_seed + (100000 if split == "train" else 200000) + offset
        return 2**52 + self.run_seed * 4 * BLOCK + SPLITS.index(split) * BLOCK + offset

    def describe(self) -> dict:
        splits = SPLITS if self.scheme == SCHEME else SPLITS[:2]
        return {"schema": self.scheme, "run_seed": self.run_seed,
                "intervals": {s: {"start": self.start(s),
                                  "capacity": BLOCK if self.scheme == SCHEME else None}
                              for s in splits},
                "development_is_holdout": False}
