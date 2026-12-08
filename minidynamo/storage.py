"""In-memory versioned storage with vector clocks and sibling detection.

Each key maps to a list of concurrent ``Versioned`` items (siblings). A vector
clock is a dict mapping ``node_id -> int`` counter. On ``put``, any stored
versions causally dominated by the incoming version are pruned, while
concurrent versions are preserved as siblings.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Literal

VectorClock = dict[str, int]
CausalOrder = Literal["equal", "before", "after", "concurrent"]


def vc_normalize(raw: Any) -> VectorClock:
    """Validate and normalize a vector clock dict ``{node_id: counter}``.

    Also accepts legacy ``{"node": id, "counter": n}`` dicts for backwards
    compatibility with early unit tests.
    """
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise ValueError("vector clock must be a dict")
    if set(raw.keys()) == {"node", "counter"} and isinstance(raw.get("node"), str) and isinstance(raw.get("counter"), int):
        cnt = int(raw["counter"])
        return {raw["node"]: cnt} if cnt > 0 else {}
    clock: VectorClock = {}
    for k, v in raw.items():
        if not isinstance(k, str) or not k:
            raise ValueError("vector clock keys must be non-empty node id strings")
        if isinstance(v, bool) or not isinstance(v, int) or v < 0:
            raise ValueError(f"vector clock counter for {k!r} must be a non-negative int")
        if v > 0:
            clock[k] = v
    return clock


def vc_compare(a: VectorClock, b: VectorClock) -> CausalOrder:
    """Compare two vector clocks.

    Returns:
      - ``"equal"``:      a == b everywhere
      - ``"after"``:      a >= b everywhere and a > b on at least one node (a dominates b)
      - ``"before"``:     b >= a everywhere and b > a on at least one node (b dominates a)
      - ``"concurrent"``: neither dominates the other
    """
    ca = vc_normalize(a)
    cb = vc_normalize(b)
    keys = ca.keys() | cb.keys()
    a_gt_b = False
    b_gt_a = False
    for k in keys:
        va = ca.get(k, 0)
        vb = cb.get(k, 0)
        if va > vb:
            a_gt_b = True
        elif vb > va:
            b_gt_a = True
        if a_gt_b and b_gt_a:
            return "concurrent"
    if a_gt_b:
        return "after"
    if b_gt_a:
        return "before"
    return "equal"


def vc_dominates(a: VectorClock, b: VectorClock) -> bool:
    """True iff vector clock ``a`` strictly causally dominates ``b``."""
    return vc_compare(a, b) == "after"


def vc_merge(clocks: Iterable[VectorClock]) -> VectorClock:
    """Element-wise maximum across a collection of vector clocks."""
    merged: VectorClock = {}
    for c in clocks:
        norm = vc_normalize(c)
        for k, v in norm.items():
            if v > merged.get(k, 0):
                merged[k] = v
    return merged


def vc_increment(clock: VectorClock, node_id: str) -> VectorClock:
    """Return a new vector clock with ``node_id``'s counter incremented by 1."""
    out = vc_normalize(clock)
    out[node_id] = out.get(node_id, 0) + 1
    return out


def vc_from_context(context: Any) -> VectorClock:
    """Extract and merge a vector clock from a client-supplied context.

    Accepts:
      - ``None`` -> ``{}``
      - A vector clock dict ``{"n1": 2, "n2": 1}``
      - A list of vector clock dicts or versioned item dicts ``[{"value": ..., "version": {...}}]``
    """
    if context is None:
        return {}
    if isinstance(context, dict):
        if "version" in context and isinstance(context["version"], dict):
            return vc_normalize(context["version"])
        return vc_normalize(context)
    if isinstance(context, list):
        clocks: list[VectorClock] = []
        for entry in context:
            if isinstance(entry, dict) and "version" in entry and isinstance(entry["version"], dict):
                clocks.append(vc_normalize(entry["version"]))
            elif isinstance(entry, dict):
                clocks.append(vc_normalize(entry))
            else:
                raise ValueError("context list elements must be dicts")
        return vc_merge(clocks)
    raise ValueError("context must be a vector clock dict, a list of clocks, or None")


@dataclass(frozen=True)
class Versioned:
    value: str
    version: VectorClock

    def to_dict(self) -> dict[str, Any]:
        return {"value": self.value, "version": self.version}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Versioned":
        if not isinstance(d, dict) or not isinstance(d.get("value"), str):
            raise ValueError("versioned item needs a string 'value'")
        version = d.get("version") or {}
        if not isinstance(version, dict):
            raise ValueError("'version' must be an object")
        return cls(value=d["value"], version=vc_normalize(version))


def prune_versions(items: Iterable[Versioned]) -> list[Versioned]:
    """Keep only causally maximal (non-dominated) versions.

    - Strictly dominated versions are dropped.
    - If two items have the exact same vector clock, the later item in ``items``
      wins (so idempotent re-puts deduplicate and same-clock updates overwrite).
    - Concurrent versions (siblings) are all retained.
    """
    deduped: list[Versioned] = []
    for item in items:
        norm_item = Versioned(item.value, vc_normalize(item.version))
        deduped = [existing for existing in deduped if vc_compare(norm_item.version, existing.version) != "equal"]
        deduped.append(norm_item)

    maximal: list[Versioned] = []
    for i, candidate in enumerate(deduped):
        dominated = any(
            j != i and vc_dominates(other.version, candidate.version)
            for j, other in enumerate(deduped)
        )
        if not dominated:
            maximal.append(candidate)
    return maximal


class Storage:
    """Not thread-safe; intended for use from a single asyncio event loop."""

    def __init__(self) -> None:
        self._data: dict[str, list[Versioned]] = {}

    def get(self, key: str) -> list[Versioned]:
        return list(self._data.get(key, ()))

    def put(self, key: str, item: Versioned) -> None:
        existing = self._data.get(key, ())
        self._data[key] = prune_versions([*existing, item])

    def __contains__(self, key: str) -> bool:
        return key in self._data

    def __len__(self) -> int:
        return len(self._data)

    def keys(self) -> list[str]:
        return list(self._data)

