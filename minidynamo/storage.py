"""In-memory versioned storage.

Each key maps to a list of versions. For now a put replaces whatever is stored
(single version per key). Once vector clocks land, ``put`` will keep concurrent
versions as siblings and drop dominated ones; the list-of-versions shape and
the wire format stay the same.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class Versioned:
    value: str
    # Placeholder version metadata, e.g. {"node": "n1", "counter": 7}.
    # Will become a vector clock.
    version: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {"value": self.value, "version": self.version}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Versioned":
        if not isinstance(d, dict) or not isinstance(d.get("value"), str):
            raise ValueError("versioned item needs a string 'value'")
        version = d.get("version") or {}
        if not isinstance(version, dict):
            raise ValueError("'version' must be an object")
        return cls(value=d["value"], version=version)


class Storage:
    """Not thread-safe; intended for use from a single asyncio event loop."""

    def __init__(self) -> None:
        self._data: dict[str, list[Versioned]] = {}

    def get(self, key: str) -> list[Versioned]:
        return list(self._data.get(key, ()))

    def put(self, key: str, item: Versioned) -> None:
        self._data[key] = [item]

    def __contains__(self, key: str) -> bool:
        return key in self._data

    def __len__(self) -> int:
        return len(self._data)

    def keys(self) -> list[str]:
        return list(self._data)
