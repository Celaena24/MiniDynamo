"""End-to-end: real node subprocesses managed by Cluster."""

import asyncio

from conftest import make_config

from minidynamo import protocol as P
from minidynamo.client import Client
from minidynamo.cluster import Cluster


async def test_five_node_cluster(tmp_path):
    cfg = make_config(5, N=3, R=2, W=2)
    path = tmp_path / "cluster.json"
    cfg.to_file(path)

    async with Cluster(path, log_dir=tmp_path / "logs") as cluster:
        # Every node answers and can coordinate writes.
        for nid in cfg.node_ids:
            async with Client.for_node(cfg, nid) as c:
                assert (await c.ping())["node"] == nid
                assert (await c.put(f"key-{nid}", f"val-{nid}"))["ok"]

        # Any node can read any key (R + W > N, so reads see the latest write).
        for reader in cfg.node_ids:
            async with Client.for_node(cfg, reader) as c:
                for writer in cfg.node_ids:
                    resp = await c.get(f"key-{writer}")
                    assert [v["value"] for v in resp["values"]] == [f"val-{writer}"], resp

        # Concurrent load against one node.
        async def worker(i):
            async with Client.for_node(cfg, "n1", name=f"w{i}") as c:
                for j in range(25):
                    assert (await c.put(f"w{i}-{j}", "x" * 1024))["ok"]

        await asyncio.gather(*(worker(i) for i in range(8)))

        # Crash a node: clients to it fail fast, and with N=3, W=2, R=2 one
        # failed replica is tolerated, so every key stays readable and writable.
        cluster.kill("n3")
        assert not cluster.is_alive("n3")
        async with Client.for_node(cfg, "n3", timeout=0.5) as c:
            assert (await c.ping())["error"] == P.UNREACHABLE
        async with Client.for_node(cfg, "n1") as c:
            for writer in cfg.node_ids:
                assert (await c.get(f"key-{writer}"))["ok"]
                assert (await c.put(f"key-{writer}", "after-crash"))["ok"]

        # Restart it. Its storage is empty (in-memory only), but quorum reads
        # through it still succeed because the other replicas have the data.
        cluster.start_node("n3")
        await cluster.wait_ready(["n3"])
        async with Client.for_node(cfg, "n3") as c:
            assert (await c.get("key-n1"))["ok"]

    assert not any(cluster.is_alive(n) for n in cfg.node_ids)


async def test_cluster_overrides_reach_node_processes(tmp_path):
    cfg = make_config(5, N=3, R=2, W=2)
    path = tmp_path / "cluster.json"
    cfg.to_file(path)

    async with Cluster(path, overrides={"R": 1, "W": 3}) as cluster:
        assert (cluster.config.R, cluster.config.W) == (1, 3)
        async with Client.for_node(cfg, "n1") as c:
            resp = await c.put("k", "v")
        # W=3 means the coordinator waited for all three replicas.
        assert resp["ok"] and resp["acks"] == 3
        tmp_config = cluster.config_path
        assert tmp_config.exists()
    assert not tmp_config.exists()
