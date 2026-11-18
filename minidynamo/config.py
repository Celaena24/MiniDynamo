"""Cluster configuration loaded from a JSON file."""

from __future__ import annotations

import dataclasses
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class NodeInfo:
    id: str
    host: str
    port: int


@dataclass(frozen=True)
class ClusterConfig:
    nodes: tuple[NodeInfo, ...]
    N: int = 3
    R: int = 2
    W: int = 2
    vnodes: int = 64
    connect_timeout_ms: int = 200
    rpc_timeout_ms: int = 500
    request_timeout_ms: int = 1000
    _by_id: dict[str, NodeInfo] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "nodes", tuple(self.nodes))
        object.__setattr__(self, "_by_id", {n.id: n for n in self.nodes})
        self.validate()

    def validate(self) -> None:
        if not self.nodes:
            raise ValueError("config needs at least one node")
        if len(self._by_id) != len(self.nodes):
            raise ValueError("node ids must be unique")
        addrs = {(n.host, n.port) for n in self.nodes}
        if len(addrs) != len(self.nodes):
            raise ValueError("node host:port pairs must be unique")
        if not 1 <= self.N <= len(self.nodes):
            raise ValueError(f"N={self.N} must be between 1 and the number of nodes ({len(self.nodes)})")
        if not 1 <= self.R <= self.N:
            raise ValueError(f"R={self.R} must be between 1 and N={self.N}")
        if not 1 <= self.W <= self.N:
            raise ValueError(f"W={self.W} must be between 1 and N={self.N}")
        if self.vnodes < 1:
            raise ValueError("vnodes must be >= 1")
        for name in ("connect_timeout_ms", "rpc_timeout_ms", "request_timeout_ms"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")
        if self.rpc_timeout_ms >= self.request_timeout_ms:
            # The coordinator must hear back (or time out) from replicas before
            # its own request deadline, or it can never report QUORUM_NOT_MET.
            raise ValueError("rpc_timeout_ms must be less than request_timeout_ms")

    # Timeouts in seconds, for asyncio.
    @property
    def connect_timeout(self) -> float:
        return self.connect_timeout_ms / 1000

    @property
    def rpc_timeout(self) -> float:
        return self.rpc_timeout_ms / 1000

    @property
    def request_timeout(self) -> float:
        return self.request_timeout_ms / 1000

    def node(self, node_id: str) -> NodeInfo:
        try:
            return self._by_id[node_id]
        except KeyError:
            raise KeyError(f"unknown node id {node_id!r}") from None

    @property
    def node_ids(self) -> list[str]:
        return [n.id for n in self.nodes]

    def with_overrides(self, **overrides: Any) -> "ClusterConfig":
        """Return a copy with some fields replaced (e.g. N/R/W for an experiment)."""
        return dataclasses.replace(self, **overrides)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "ClusterConfig":
        d = dict(d)
        nodes = tuple(NodeInfo(id=str(n["id"]), host=str(n["host"]), port=int(n["port"])) for n in d.pop("nodes"))
        known = {f.name for f in dataclasses.fields(cls) if f.init} - {"nodes"}
        unknown = set(d) - known
        if unknown:
            raise ValueError(f"unknown config keys: {sorted(unknown)}")
        return cls(nodes=nodes, **d)

    @classmethod
    def from_file(cls, path: str | Path) -> "ClusterConfig":
        with open(path) as f:
            return cls.from_dict(json.load(f))

    def to_dict(self) -> dict[str, Any]:
        d = {f.name: getattr(self, f.name) for f in dataclasses.fields(self) if f.init}
        d["nodes"] = [dataclasses.asdict(n) for n in self.nodes]
        return d

    def to_file(self, path: str | Path) -> None:
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=2)
