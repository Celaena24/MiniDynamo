import socket

import pytest

from minidynamo.config import ClusterConfig, NodeInfo
from minidynamo.node import Node


def free_ports(n: int) -> list[int]:
    socks = []
    try:
        for _ in range(n):
            s = socket.socket()
            s.bind(("127.0.0.1", 0))
            socks.append(s)
        return [s.getsockname()[1] for s in socks]
    finally:
        for s in socks:
            s.close()


def make_config(n: int = 3, **overrides) -> ClusterConfig:
    nodes = [NodeInfo(f"n{i + 1}", "127.0.0.1", p) for i, p in enumerate(free_ports(n))]
    params = {"N": min(3, n), "R": 1, "W": 1, "rpc_timeout_ms": 300, "request_timeout_ms": 1000}
    params.update(overrides)
    return ClusterConfig(nodes=nodes, **params)


@pytest.fixture
async def nodes():
    """Three in-process nodes, started and stopped around the test.

    N=R=W=3, so every node replicates every key and each request waits for all
    replicas, which keeps these tests deterministic.
    """
    cfg = make_config(3, N=3, R=3, W=3)
    ns = {nid: Node(nid, cfg) for nid in cfg.node_ids}
    for n in ns.values():
        await n.start()
    yield ns
    for n in ns.values():
        await n.stop()
