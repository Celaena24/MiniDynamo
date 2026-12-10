"""Subprocess cluster tests for FAULT RPCs: delays, bidirectional partitions, heal, and kill."""

from __future__ import annotations

import time

from conftest import make_config

from minidynamo import protocol as P
from minidynamo.client import Client
from minidynamo.cluster import Cluster


async def test_subprocess_bidirectional_partition_and_heal(tmp_path):
    cfg = make_config(5, N=3, R=2, W=2, rpc_timeout_ms=150, request_timeout_ms=600)
    cfg_path = tmp_path / "cluster.json"
    cfg.to_file(cfg_path)

    async with Cluster(cfg_path) as cluster:
        # Partition {n1, n2} from {n3, n4, n5} bidirectionally
        await cluster.partition(["n1", "n2"], ["n3", "n4", "n5"])

        async with Client.for_node(cfg, "n1") as c1, Client.for_node(cfg, "n3") as c3:
            f1 = await c1.fault()
            f3 = await c3.fault()
            assert set(f1["blocked"]) == {"n3", "n4", "n5"}
            assert set(f3["blocked"]) == {"n1", "n2"}

            # Find a key whose 3 replicas are all in {n3, n4, n5}
            from minidynamo.ring import Ring

            ring = Ring(cfg.node_ids, cfg.vnodes)
            key = next(
                f"k{i}"
                for i in range(1000)
                if set(ring.preference_list(f"k{i}", 3)) <= {"n3", "n4", "n5"}
            )

            # Coordinator in minority {n1, n2} cannot reach any replica -> QUORUM_NOT_MET (0 acks)
            resp_min = await c1.put(key, "from-minority")
            assert not resp_min["ok"] and resp_min["error"] == P.QUORUM_NOT_MET and resp_min["acks"] == 0

            # Coordinator in majority {n3, n4, n5} reaches all 3 replicas -> succeeds
            resp_maj = await c3.put(key, "from-majority")
            assert resp_maj["ok"]

        # Heal partition: minority coordinator can now read and write again
        await cluster.heal()
        async with Client.for_node(cfg, "n1") as c1:
            assert (await c1.fault())["blocked"] == []
            got = await c1.get(key)
            assert got["ok"] and [v["value"] for v in got["values"]] == ["from-majority"]


async def test_subprocess_rpc_delay_injection(tmp_path):
    cfg = make_config(3, N=3, R=3, W=3, rpc_timeout_ms=500, request_timeout_ms=1000)
    cfg_path = tmp_path / "cluster.json"
    cfg.to_file(cfg_path)

    async with Cluster(cfg_path) as cluster:
        await cluster.delay_node("n3", 120.0)
        async with Client.for_node(cfg, "n1") as c1:
            t0 = time.monotonic()
            resp = await c1.put("k", "delayed")
            elapsed_ms = (time.monotonic() - t0) * 1000
            assert resp["ok"] and resp["acks"] == 3
            assert elapsed_ms >= 100.0

        await cluster.heal()
        async with Client.for_node(cfg, "n1") as c1:
            t0 = time.monotonic()
            resp = await c1.put("k", "fast")
            elapsed_ms = (time.monotonic() - t0) * 1000
            assert resp["ok"]
            assert elapsed_ms < 80.0


async def test_heal_clears_delays_and_partitions_on_every_node(tmp_path):
    cfg = make_config(5, N=3, R=2, W=2)
    cfg_path = tmp_path / "cluster.json"
    cfg.to_file(cfg_path)

    async with Cluster(cfg_path) as cluster:
        await cluster.delay_node("n5", 30.0)
        await cluster.partition(["n1", "n2"], ["n3", "n4"])
        async with Client.for_node(cfg, "n1") as c:
            state = await c.fault()
        assert set(state["blocked"]) == {"n3", "n4"} and "n5" in state["delays"]

        await cluster.heal()
        for nid in cfg.node_ids:
            async with Client.for_node(cfg, nid) as c:
                state = await c.fault()
            assert state["delays"] == {} and state["blocked"] == [], (nid, state)
