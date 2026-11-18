"""Consistent hash ring with virtual nodes.

Pure and deterministic (no I/O), so it can be used both by nodes for request
routing and by offline experiments (key reassignment, load balance).

Hash space is 64 bits: the first 8 bytes of MD5, big-endian. Each physical node
owns ``vnodes`` tokens at hash(f"{node_id}#{i}"). A key belongs to the first
token at or after its hash, walking clockwise and wrapping at the end.
"""

from __future__ import annotations

import bisect
import hashlib
from typing import Iterable

RING_SIZE = 1 << 64


def hash_key(s: str) -> int:
    return int.from_bytes(hashlib.md5(s.encode("utf-8")).digest()[:8], "big")


class Ring:
    def __init__(self, nodes: Iterable[str] = (), vnodes: int = 64) -> None:
        if vnodes < 1:
            raise ValueError("vnodes must be >= 1")
        self.vnodes = vnodes
        self._nodes: list[str] = []
        self._tokens: list[int] = []
        self._owners: list[str] = []
        for node in nodes:
            if node in self._nodes:
                raise ValueError(f"duplicate node {node!r}")
            self._nodes.append(node)
        self._rebuild()

    # ------------------------------------------------------------- membership

    @property
    def nodes(self) -> list[str]:
        return list(self._nodes)

    def __len__(self) -> int:
        return len(self._nodes)

    def __contains__(self, node: str) -> bool:
        return node in self._nodes

    def add_node(self, node: str) -> None:
        if node in self._nodes:
            raise ValueError(f"{node!r} is already in the ring")
        self._nodes.append(node)
        self._rebuild()

    def remove_node(self, node: str) -> None:
        self._nodes.remove(node)
        self._rebuild()

    def tokens_for(self, node: str) -> list[int]:
        return [hash_key(f"{node}#{i}") for i in range(self.vnodes)]

    def _rebuild(self) -> None:
        # Sort by (token, node) so ties, however unlikely, break deterministically.
        pairs = sorted((tok, node) for node in self._nodes for tok in self.tokens_for(node))
        self._tokens = [t for t, _ in pairs]
        self._owners = [n for _, n in pairs]

    # ----------------------------------------------------------------- lookup

    def _first_index(self, h: int) -> int:
        if not self._tokens:
            raise LookupError("ring is empty")
        return bisect.bisect_left(self._tokens, h) % len(self._tokens)

    def lookup(self, key: str) -> str:
        """The node that owns ``key`` (first replica in its preference list)."""
        return self._owners[self._first_index(hash_key(key))]

    def preference_list(self, key: str, n: int) -> list[str]:
        """The first ``n`` distinct physical nodes clockwise from ``key``."""
        return self.preference_list_for_hash(hash_key(key), n)

    def preference_list_for_hash(self, h: int, n: int) -> list[str]:
        if not 1 <= n <= len(self._nodes):
            raise ValueError(f"n={n} must be between 1 and the number of nodes ({len(self._nodes)})")
        start = self._first_index(h)
        result: list[str] = []
        seen: set[str] = set()
        total = len(self._owners)
        for i in range(total):
            owner = self._owners[(start + i) % total]
            if owner not in seen:
                seen.add(owner)
                result.append(owner)
                if len(result) == n:
                    break
        return result

    # ------------------------------------------------------------- analysis

    def ownership(self) -> dict[str, float]:
        """Fraction of the hash space for which each node is the primary owner."""
        share = dict.fromkeys(self._nodes, 0)
        if not self._tokens:
            return {}
        prev = self._tokens[-1] - RING_SIZE  # range ending at tokens[0] wraps around
        for tok, owner in zip(self._tokens, self._owners):
            share[owner] += tok - prev
            prev = tok
        return {node: s / RING_SIZE for node, s in share.items()}
