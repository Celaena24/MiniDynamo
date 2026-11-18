"""End-to-end: real node subprocesses managed by Cluster."""

import asyncio

from conftest import make_config

from minidynamo import protocol as P
from minidynamo.client import Client
from minidynamo.cluster import Cluster


async def test_five_node_cluster(tmp_path):
    cfg = make_config(5)
    path = tmp_path / "cluster.json"
    cfg.to_file(path)

    async with Cluster(path, log_dir=tmp_path / "logs") as cluster:
        # Every node answers and serves its own GET/PUT.
        for nid in cfg.node_ids:
            async with Client.for_node(cfg, nid) as c:
                assert (await c.ping())["node"] == nid
                assert (await c.put(f"key-{nid}", f"val-{nid}"))["ok"]
                assert (await c.get(f"key-{nid}"))["values"][0]["value"] == f"val-{nid}"

        # Concurrent load against one node.
        async def worker(i):
            async with Client.for_node(cfg, "n1", name=f"w{i}") as c:
                for j in range(25):
                    assert (await c.put(f"w{i}-{j}", "x" * 1024))["ok"]

        await asyncio.gather(*(worker(i) for i in range(8)))

        # Crash a node: clients to it fail fast, the rest keep working.
        cluster.kill("n3")
        assert not cluster.is_alive("n3")
        async with Client.for_node(cfg, "n3", timeout=0.5) as c:
            assert (await c.ping())["error"] == P.UNREACHABLE
        async with Client.for_node(cfg, "n1") as c:
            assert (await c.get("key-n1"))["ok"]

        # Restart it (state is lost: storage is in-memory only).
        cluster.start_node("n3")
        await cluster.wait_ready(["n3"])
        async with Client.for_node(cfg, "n3") as c:
            assert (await c.get("key-n3"))["error"] == P.NOT_FOUND

    assert not any(cluster.is_alive(n) for n in cfg.node_ids)
