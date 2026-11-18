"""YCSB-style workload generation: key popularity, op mix, and values.

Everything is driven by NumPy generators seeded from (seed, client index), so
the same seed always yields the same per-client sequence of operations,
independent of timing, responses, or how coordinators are chosen.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator

import numpy as np

# YCSB core workloads: fraction of operations that are reads (the rest are updates).
WORKLOADS = {"A": 0.50, "B": 0.95}
DISTRIBUTIONS = ("zipf", "uniform")
DEFAULT_THETA = 0.99  # YCSB's default Zipfian constant
WRITE_ID_SEP = "#"
_BATCH = 4096

# Separate random streams per client so changing one aspect (e.g. value size)
# does not shift the key sequence.
STREAM_OPS = 0
STREAM_VALUES = 1
STREAM_COORD = 2
STREAM_SCRAMBLE = 3


def key_name(index: int) -> str:
    return f"user{index}"


def client_rng(seed: int, client_idx: int, stream: int) -> np.random.Generator:
    return np.random.default_rng([seed, client_idx, stream])


class UniformKeys:
    def __init__(self, num_keys: int) -> None:
        self.num_keys = num_keys

    def sample(self, rng: np.random.Generator, size: int) -> np.ndarray:
        return rng.integers(0, self.num_keys, size=size)


class ZipfianKeys:
    """Bounded Zipfian over ``num_keys`` items: P(rank k) ∝ 1 / k**theta.

    numpy.random.zipf is unbounded and requires theta > 1, so we sample from
    the exact CDF instead. Ranks are scrambled to key indices with a seeded
    permutation (like YCSB's scrambled Zipfian) so hot keys are spread around
    the ring instead of being user0, user1, ...
    """

    def __init__(self, num_keys: int, theta: float = DEFAULT_THETA, seed: int = 0) -> None:
        if theta <= 0:
            raise ValueError("theta must be positive")
        self.num_keys = num_keys
        self.theta = theta
        weights = 1.0 / np.arange(1, num_keys + 1, dtype=np.float64) ** theta
        self.probs = weights / weights.sum()
        self._cdf = np.cumsum(self.probs)
        self._cdf[-1] = 1.0
        # rank -> key index. Same for every client: depends only on the run seed.
        self.rank_to_key = client_rng(seed, 0, STREAM_SCRAMBLE).permutation(num_keys)

    def sample(self, rng: np.random.Generator, size: int) -> np.ndarray:
        ranks = np.searchsorted(self._cdf, rng.random(size), side="right")
        return self.rank_to_key[np.minimum(ranks, self.num_keys - 1)]


def make_key_dist(dist: str, num_keys: int, seed: int, theta: float = DEFAULT_THETA) -> UniformKeys | ZipfianKeys:
    if dist == "uniform":
        return UniformKeys(num_keys)
    if dist == "zipf":
        return ZipfianKeys(num_keys, theta, seed)
    raise ValueError(f"unknown distribution {dist!r}; choose from {DISTRIBUTIONS}")


def make_value(write_id: str, size: int, rng: np.random.Generator) -> str:
    """A ``size``-byte ASCII value that starts with ``write_id`` + '#'.

    The embedded write id lets analysis tell exactly which write a read returned
    (for stale-read measurement).
    """
    prefix = write_id + WRITE_ID_SEP
    fill = max(0, size - len(prefix))
    return prefix + rng.integers(97, 123, size=fill, dtype=np.uint8).tobytes().decode("ascii")


def write_id_of(value: str) -> str:
    return value.split(WRITE_ID_SEP, 1)[0]


@dataclass(frozen=True)
class Op:
    kind: str  # "GET" or "PUT"
    key: str
    value: str | None = None
    write_id: str | None = None


def op_stream(
    workload: str,
    keys: UniformKeys | ZipfianKeys,
    seed: int,
    client_idx: int,
    value_size: int = 1024,
) -> Iterator[Op]:
    """Infinite deterministic stream of operations for one client."""
    if workload not in WORKLOADS:
        raise ValueError(f"unknown workload {workload!r}; choose from {sorted(WORKLOADS)}")
    read_fraction = WORKLOADS[workload]
    op_rng = client_rng(seed, client_idx, STREAM_OPS)
    value_rng = client_rng(seed, client_idx, STREAM_VALUES)
    seq = 0
    while True:
        is_read = op_rng.random(_BATCH) < read_fraction
        key_idx = keys.sample(op_rng, _BATCH)
        for read, k in zip(is_read, key_idx):
            if read:
                yield Op("GET", key_name(int(k)))
            else:
                wid = f"c{client_idx}-{seq}"
                yield Op("PUT", key_name(int(k)), make_value(wid, value_size, value_rng), wid)
            seq += 1
