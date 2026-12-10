"""End-to-end: real node subprocesses managed by Cluster."""

import asyncio

from conftest import make_config

from minidynamo import protocol as P
from minidynamo.client import Client
from minidynamo.cluster import Cluster
from minidynamo.ring import Ring


def key_where(cfg, pred, n=3):
    """First key ``k{i}`` whose preference list satisfies ``pred``."""
    ring = Ring(cfg.node_ids, cfg.vnodes)
    return next(f"k{i}" for i in range(10_000) if pred(set(ring.preference_list(f"k{i}", n))))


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


async def test_restarted_node_keeps_new_blind_writes(tmp_path):
    cfg = make_config(5, N=3, R=3, W=3)
    path = tmp_path / "cluster.json"
    cfg.to_file(path)
    key = key_where(cfg, lambda reps: "n1" in reps)

    async with Cluster(path) as cluster:
        async with Client.for_node(cfg, "n1") as c:
            for i in range(3):
                assert (await c.put(key, f"v{i}"))["ok"]

        cluster.kill("n1")
        cluster.start_node("n1")
        await cluster.wait_ready(["n1"])

        async with Client.for_node(cfg, "n1") as c:
            assert (await c.put(key, "after-restart"))["ok"]
        for reader in cfg.node_ids:
            async with Client.for_node(cfg, reader) as c:
                got = await c.get(key)
            assert [v["value"] for v in got["values"]] == ["after-restart"], (reader, got)


async def test_two_crashed_nodes_only_block_keys_they_both_replicate(tmp_path):
    cfg = make_config(5, N=3, R=2, W=2)
    path = tmp_path / "cluster.json"
    cfg.to_file(path)
    both_dead = key_where(cfg, lambda reps: {"n4", "n5"} <= reps)
    none_dead = key_where(cfg, lambda reps: not reps & {"n4", "n5"})

    async with Cluster(path) as cluster:
        cluster.kill("n4")
        cluster.kill("n5")
        async with Client.for_node(cfg, "n1") as c:
            assert (await c.put(both_dead, "v"))["error"] == P.QUORUM_NOT_MET
            assert (await c.get(both_dead))["error"] == P.QUORUM_NOT_MET
            assert (await c.put(none_dead, "v"))["ok"]
            got = await c.get(none_dead)
            assert got["ok"] and [v["value"] for v in got["values"]] == ["v"]


async def test_graceful_stop_and_restart_serves_quorum_reads(tmp_path):
    cfg = make_config(5, N=3, R=2, W=2)
    path = tmp_path / "cluster.json"
    cfg.to_file(path)
    key = key_where(cfg, lambda reps: "n2" in reps)

    async with Cluster(path) as cluster:
        async with Client.for_node(cfg, "n1") as c:
            assert (await c.put(key, "before-stop"))["ok"]

        cluster.stop("n2")
        assert not cluster.is_alive("n2")
        cluster.start_node("n2")
        await cluster.wait_ready(["n2"])

        async with Client.for_node(cfg, "n2") as c:
            assert (await c.ping())["node"] == "n2"
            got = await c.get(key)
        assert got["ok"] and [v["value"] for v in got["values"]] == ["before-stop"]
