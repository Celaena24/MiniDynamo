"""Replication and R/W quorum behavior on in-process 5-node clusters.

"Killing" a replica here means stopping its server, so RPCs to it fail fast
with UNREACHABLE. Slow or partitioned replicas use the coordinator's
delay/block hooks.
"""

import asyncio
import contextlib
import time

from conftest import make_config

from minidynamo import protocol as P
from minidynamo.client import Client
from minidynamo.node import Node

KEY = "user42"


@contextlib.asynccontextmanager
async def cluster(N, R, W, **kw):
    cfg = make_config(5, N=N, R=R, W=W, **kw)
    nodes = {nid: Node(nid, cfg) for nid in cfg.node_ids}
    for n in nodes.values():
        await n.start()
    try:
        yield cfg, nodes
    finally:
        for n in nodes.values():
            await n.stop()


def roles(nodes, key=KEY):
    """(replicas, a coordinator that is not a replica) for ``key``."""
    any_node = next(iter(nodes.values()))
    replicas = any_node.ring.preference_list(key, any_node.config.N)
    outsider = next(nid for nid in nodes if nid not in replicas)
    return replicas, outsider


async def put(cfg, via, key, value):
    async with Client.for_node(cfg, via) as c:
        return await c.put(key, value)


async def get(cfg, via, key):
    async with Client.for_node(cfg, via) as c:
        return await c.get(key)


def stored(node, key=KEY):
    return [v.value for v in node.storage.get(key)]


async def eventually(cond, timeout=1.0):
    deadline = time.monotonic() + timeout
    while not cond():
        assert time.monotonic() < deadline, "condition not met in time"
        await asyncio.sleep(0.01)


# ------------------------------------------------------------- placement


async def test_write_lands_on_exactly_the_preference_list():
    async with cluster(3, 2, 2) as (cfg, nodes):
        replicas, outsider = roles(nodes)
        resp = await put(cfg, outsider, KEY, "v")
        assert resp["ok"] and resp["replicas"] == replicas
        await eventually(lambda: all(stored(nodes[r]) == ["v"] for r in replicas))
        assert all(stored(nodes[n]) == [] for n in nodes if n not in replicas)


async def test_every_node_routes_keys_identically():
    async with cluster(3, 2, 2) as (cfg, nodes):
        rings = [n.ring for n in nodes.values()]
        for i in range(500):
            assert len({tuple(r.preference_list(f"k{i}", 3)) for r in rings}) == 1


async def test_any_node_can_coordinate_reads_and_writes():
    async with cluster(3, 2, 2) as (cfg, nodes):
        for i, writer in enumerate(cfg.node_ids):
            assert (await put(cfg, writer, f"k{i}", f"v{i}"))["ok"]
        for reader in cfg.node_ids:
            for i in range(len(cfg.node_ids)):
                resp = await get(cfg, reader, f"k{i}")
                assert [v["value"] for v in resp["values"]] == [f"v{i}"]


async def test_coordinator_that_is_a_replica_stores_locally():
    async with cluster(3, 3, 3) as (cfg, nodes):
        replicas, _ = roles(nodes)
        assert (await put(cfg, replicas[0], KEY, "v"))["acks"] == 3
        assert all(stored(nodes[r]) == ["v"] for r in replicas)


async def test_get_missing_key_is_not_found_after_quorum():
    async with cluster(3, 2, 2) as (cfg, nodes):
        resp = await get(cfg, "n1", "never-written")
        assert resp["error"] == P.NOT_FOUND and resp["acks"] >= 2


# ----------------------------------------------- quorums with failed replicas


async def test_r2w2_tolerates_one_failure():
    async with cluster(3, 2, 2) as (cfg, nodes):
        replicas, outsider = roles(nodes)
        await nodes[replicas[0]].stop()
        w = await put(cfg, outsider, KEY, "v")
        assert w["ok"] and w["acks"] == 2
        r = await get(cfg, outsider, KEY)
        assert r["ok"] and [v["value"] for v in r["values"]] == ["v"]


async def test_r2w2_fails_with_two_failures():
    async with cluster(3, 2, 2) as (cfg, nodes):
        replicas, outsider = roles(nodes)
        assert (await put(cfg, outsider, KEY, "v"))["ok"]
        for r in replicas[:2]:
            await nodes[r].stop()
        w = await put(cfg, outsider, KEY, "v2")
        # acks counts replies received before the coordinator decided. Two
        # fast failures already make W=2 impossible, so it may not wait for
        # the live replica.
        assert w["error"] == P.QUORUM_NOT_MET and w["acks"] <= 1
        r = await get(cfg, outsider, KEY)
        assert r["error"] == P.QUORUM_NOT_MET and r["acks"] <= 1


async def test_r1w3_one_failure_blocks_writes_not_reads():
    async with cluster(3, 1, 3) as (cfg, nodes):
        replicas, outsider = roles(nodes)
        assert (await put(cfg, outsider, KEY, "v"))["ok"]
        await nodes[replicas[0]].stop()
        assert (await put(cfg, outsider, KEY, "v2"))["error"] == P.QUORUM_NOT_MET
        r = await get(cfg, outsider, KEY)
        assert r["ok"] and r["acks"] >= 1


async def test_r3w1_one_failure_blocks_reads_not_writes():
    async with cluster(3, 3, 1) as (cfg, nodes):
        replicas, outsider = roles(nodes)
        assert (await put(cfg, outsider, KEY, "v"))["ok"]
        await nodes[replicas[0]].stop()
        assert (await put(cfg, outsider, KEY, "v2"))["ok"]
        r = await get(cfg, outsider, KEY)
        assert r["error"] == P.QUORUM_NOT_MET and r["acks"] <= 2


async def test_n1_single_replica_failure_blocks_reads_and_writes():
    async with cluster(1, 1, 1) as (cfg, nodes):
        replicas, outsider = roles(nodes)
        assert replicas == [nodes[outsider].ring.lookup(KEY)]
        assert (await put(cfg, outsider, KEY, "v"))["ok"]
        await nodes[replicas[0]].stop()
        assert (await put(cfg, outsider, KEY, "v2"))["error"] == P.QUORUM_NOT_MET
        assert (await get(cfg, outsider, KEY))["error"] == P.QUORUM_NOT_MET


async def test_r2w2_write_visible_from_another_coordinator_with_one_failure():
    # R + W > N: any read quorum overlaps the write quorum, even with a replica down.
    async with cluster(3, 2, 2) as (cfg, nodes):
        replicas, outsider = roles(nodes)
        other = next(n for n in nodes if n not in replicas and n != outsider)
        await nodes[replicas[1]].stop()
        assert (await put(cfg, outsider, KEY, "v"))["ok"]
        r = await get(cfg, other, KEY)
        assert r["ok"] and [v["value"] for v in r["values"]] == ["v"]


async def test_r1w1_survives_two_failures():
    async with cluster(3, 1, 1) as (cfg, nodes):
        replicas, outsider = roles(nodes)
        for r in replicas[:2]:
            await nodes[r].stop()
        assert (await put(cfg, outsider, KEY, "v"))["ok"]
        r = await get(cfg, outsider, KEY)
        assert r["ok"] and [v["value"] for v in r["values"]] == ["v"]


async def test_all_replicas_down():
    async with cluster(3, 1, 1) as (cfg, nodes):
        replicas, outsider = roles(nodes)
        for r in replicas:
            await nodes[r].stop()
        assert (await put(cfg, outsider, KEY, "v"))["error"] == P.QUORUM_NOT_MET
        assert (await get(cfg, outsider, KEY))["error"] == P.QUORUM_NOT_MET


async def test_failed_write_is_not_rolled_back():
    # Dynamo semantics: QUORUM_NOT_MET means "not confirmed", not "not applied".
    async with cluster(3, 1, 3) as (cfg, nodes):
        replicas, outsider = roles(nodes)
        await nodes[replicas[0]].stop()
        assert (await put(cfg, outsider, KEY, "v"))["error"] == P.QUORUM_NOT_MET
        # The coordinator may reply before the live replicas finish writing.
        await eventually(lambda: stored(nodes[replicas[1]]) == ["v"] and stored(nodes[replicas[2]]) == ["v"])


async def test_unreachable_replicas_fail_fast():
    # Two replicas down and W=2 is impossible: don't wait for the third.
    async with cluster(3, 2, 2, rpc_timeout_ms=500) as (cfg, nodes):
        replicas, outsider = roles(nodes)
        for r in replicas[:2]:
            await nodes[r].stop()
        t0 = time.monotonic()
        assert (await put(cfg, outsider, KEY, "v"))["error"] == P.QUORUM_NOT_MET
        assert time.monotonic() - t0 < 0.2


# ------------------------------------------------- restarted coordinator


async def test_restarted_coordinator_blind_put_is_not_lost():
    # A restarted node starts with empty clocks. Without recovering the key's
    # clock from peers, its blind PUT would be pruned as dominated.
    async with cluster(3, 3, 3) as (cfg, nodes):
        replicas, _ = roles(nodes)
        coord = replicas[0]
        for i in range(3):
            assert (await put(cfg, coord, KEY, f"v{i}"))["ok"]
        await nodes[coord].stop()
        nodes[coord] = Node(coord, cfg, recovering=True)
        await nodes[coord].start()
        resp = await put(cfg, coord, KEY, "after-restart")
        assert resp["ok"] and resp["version"][coord] == 4
        r = await get(cfg, coord, KEY)
        assert [v["value"] for v in r["values"]] == ["after-restart"]


async def test_recovering_coordinator_writes_when_peers_are_down():
    async with cluster(3, 1, 1, rpc_timeout_ms=150, request_timeout_ms=600) as (cfg, nodes):
        replicas, _ = roles(nodes)
        coord = replicas[0]
        for r in replicas[1:]:
            await nodes[r].stop()
        await nodes[coord].stop()
        nodes[coord] = Node(coord, cfg, recovering=True)
        await nodes[coord].start()
        resp = await put(cfg, coord, KEY, "alone")
        assert resp["ok"] and resp["version"] == {coord: 1}


# -------------------------------------------- latency: slow and partitioned


async def test_w1_returns_before_slow_replicas_then_replicates():
    async with cluster(3, 1, 1, rpc_timeout_ms=800) as (cfg, nodes):
        replicas, outsider = roles(nodes)
        coord = nodes[outsider]
        coord.delays[replicas[1]] = coord.delays[replicas[2]] = 0.3
        t0 = time.monotonic()
        resp = await put(cfg, outsider, KEY, "v")
        assert resp["ok"] and resp["acks"] == 1
        assert time.monotonic() - t0 < 0.15
        # The slow replicas still get the write in the background.
        await eventually(lambda: all(stored(nodes[r]) == ["v"] for r in replicas))


async def test_w3_waits_for_slowest_replica():
    async with cluster(3, 1, 3, rpc_timeout_ms=800) as (cfg, nodes):
        replicas, outsider = roles(nodes)
        nodes[outsider].delays[replicas[2]] = 0.3
        t0 = time.monotonic()
        assert (await put(cfg, outsider, KEY, "v"))["acks"] == 3
        assert time.monotonic() - t0 >= 0.3


async def test_partitioned_replicas_time_out_into_quorum_failure():
    async with cluster(3, 2, 2, rpc_timeout_ms=200) as (cfg, nodes):
        replicas, outsider = roles(nodes)
        nodes[outsider].blocked.update(replicas[:2])
        t0 = time.monotonic()
        resp = await put(cfg, outsider, KEY, "v")
        elapsed = time.monotonic() - t0
        assert resp["error"] == P.QUORUM_NOT_MET and resp["acks"] == 1
        assert 0.18 <= elapsed < 0.5


async def test_partition_is_per_coordinator():
    # n_out cannot reach two replicas, but another coordinator can.
    async with cluster(3, 2, 2, rpc_timeout_ms=200) as (cfg, nodes):
        replicas, outsider = roles(nodes)
        other = next(n for n in nodes if n not in replicas and n != outsider)
        nodes[outsider].blocked.update(replicas[:2])
        assert (await put(cfg, outsider, KEY, "v"))["error"] == P.QUORUM_NOT_MET
        assert (await put(cfg, other, KEY, "v"))["ok"]


# ------------------------------------------------------------- staleness


async def test_r1_can_read_stale_value():
    # A replica that missed a write serves the old value under R=1.
    async with cluster(3, 1, 1) as (cfg, nodes):
        replicas, outsider = roles(nodes)
        assert (await put(cfg, outsider, KEY, "old"))["ok"]
        await eventually(lambda: all(stored(nodes[r]) == ["old"] for r in replicas))
        # Partition the coordinator from two replicas, then write "new".
        nodes[outsider].blocked.update(replicas[1:])
        assert (await put(cfg, outsider, KEY, "new"))["ok"]
        assert stored(nodes[replicas[0]]) == ["new"]
        assert stored(nodes[replicas[1]]) == ["old"]
        # A different coordinator that only reaches the stale replica reads "old".
        other = next(n for n in nodes if n not in replicas and n != outsider)
        nodes[other].blocked.update([replicas[0], replicas[2]])
        r = await get(cfg, other, KEY)
        assert [v["value"] for v in r["values"]] == ["old"]


async def test_overlapping_quorum_prunes_dominated_version_with_vector_clocks():
    # R + W > N guarantees the newest write is among the responses. With vector
    # clocks, sequential writes through the coordinator produce a dominating
    # version that prunes the stale replica's older version on read.
    async with cluster(3, 3, 1) as (cfg, nodes):
        replicas, outsider = roles(nodes)
        assert (await put(cfg, outsider, KEY, "old"))["ok"]
        await eventually(lambda: all(stored(nodes[r]) == ["old"] for r in replicas))
        nodes[outsider].blocked.update(replicas[1:])
        assert (await put(cfg, outsider, KEY, "new"))["ok"]
        nodes[outsider].blocked.clear()
        other = next(n for n in nodes if n not in replicas and n != outsider)
        r = await get(cfg, other, KEY)
        assert [v["value"] for v in r["values"]] == ["new"]


async def test_concurrent_writes_return_both_siblings():
    # Two coordinators partitioned from different replicas write concurrently
    # from the same causal base, producing concurrent vector clocks (siblings).
    async with cluster(3, 3, 1) as (cfg, nodes):
        replicas, outsider = roles(nodes)
        other = next(n for n in nodes if n not in replicas and n != outsider)
        nodes[outsider].blocked.update(replicas[1:])
        nodes[other].blocked.update([replicas[0], replicas[2]])
        assert (await put(cfg, outsider, KEY, "branch-a"))["ok"]
        assert (await put(cfg, other, KEY, "branch-b"))["ok"]
        nodes[outsider].blocked.clear()
        nodes[other].blocked.clear()
        r = await get(cfg, outsider, KEY)
        assert sorted(v["value"] for v in r["values"]) == ["branch-a", "branch-b"]
