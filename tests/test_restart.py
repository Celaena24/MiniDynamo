"""A restarted node must not silently lose blind PUTs it coordinates.

After a restart the node's in-memory storage and vector clocks are empty. If it
versioned a blind PUT from that empty state, the new write would be causally
dominated by the versions the other replicas already hold and get pruned, even
though the client was told the write succeeded.
"""

from __future__ import annotations

from conftest import make_config

from minidynamo.client import Client
from minidynamo.cluster import Cluster
from minidynamo.node import Node


async def test_blind_put_after_in_process_restart_is_not_lost():
    cfg = make_config(3, N=3, R=3, W=3)
    nodes = {nid: Node(nid, cfg) for nid in cfg.node_ids}
    for n in nodes.values():
        await n.start()
    try:
        async with Client.for_node(cfg, "n1") as c:
            for i in range(3):
                assert (await c.put("k", f"v{i}"))["ok"]

        await nodes["n1"].stop()
        nodes["n1"] = Node("n1", cfg, recovering=True)
        await nodes["n1"].start()

        async with Client.for_node(cfg, "n1") as c:
            put = await c.put("k", "after-restart")
            assert put["ok"]
            assert put["version"]["n1"] == 4
            got = await c.get("k")
        assert [v["value"] for v in got["values"]] == ["after-restart"]
    finally:
        for n in nodes.values():
            await n.stop()


async def test_blind_put_after_subprocess_restart_is_not_lost(tmp_path):
    cfg = make_config(3, N=3, R=3, W=3)
    cfg_path = tmp_path / "cluster.json"
    cfg.to_file(cfg_path)

    async with Cluster(cfg_path) as cluster:
        async with Client.for_node(cfg, "n1") as c:
            for i in range(3):
                assert (await c.put("k", f"v{i}"))["ok"]

        cluster.kill("n1")
        cluster.start_node("n1")
        await cluster.wait_ready(["n1"])

        async with Client.for_node(cfg, "n1") as c:
            assert (await c.put("k", "after-restart"))["ok"]
        for reader in cfg.node_ids:
            async with Client.for_node(cfg, reader) as c:
                got = await c.get("k")
            assert [v["value"] for v in got["values"]] == ["after-restart"], (reader, got)


async def test_recovering_node_still_writes_when_peers_are_down():
    cfg = make_config(3, N=3, R=1, W=1, rpc_timeout_ms=150, request_timeout_ms=600)
    node = Node("n1", cfg, recovering=True)
    await node.start()
    try:
        async with Client.for_node(cfg, "n1") as c:
            put = await c.put("k", "alone")
        assert put["ok"] and put["version"] == {"n1": 1}
    finally:
        await node.stop()
