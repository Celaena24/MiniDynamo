"""Tests for stale-read measurement, per-key write serialization, and timed-out write tracking."""

from __future__ import annotations

from conftest import make_config

from loadgen.analyze import analyze_staleness
from loadgen.run import RunSpec, run_load
from minidynamo import protocol as P
from minidynamo.node import Node


def test_analyze_staleness_separates_fresh_stale_and_timed_out_writes():
    rows = [
        # Confirmed write 1 on user0 at [10, 20]
        {
            "phase": "measure",
            "op": "PUT",
            "key": "user0",
            "start_ms": 10.0,
            "end_ms": 20.0,
            "ok": 1,
            "error": "",
            "num_versions": "",
            "write_ids": "c0-1",
        },
        # Fresh GET at [25, 30] seeing c0-1
        {
            "phase": "measure",
            "op": "GET",
            "key": "user0",
            "start_ms": 25.0,
            "end_ms": 30.0,
            "ok": 1,
            "error": "",
            "num_versions": 1,
            "write_ids": "c0-1",
        },
        # Stale GET at [31, 35] seeing initial load-0 instead of c0-1
        {
            "phase": "measure",
            "op": "GET",
            "key": "user0",
            "start_ms": 31.0,
            "end_ms": 35.0,
            "ok": 1,
            "error": "",
            "num_versions": 1,
            "write_ids": "load-0",
        },
        # Timed-out / failed-quorum write c1-2 at [40, 240]
        {
            "phase": "measure",
            "op": "PUT",
            "key": "user0",
            "start_ms": 40.0,
            "end_ms": 240.0,
            "ok": 0,
            "error": P.QUORUM_NOT_MET,
            "num_versions": "",
            "write_ids": "c1-2",
        },
        # GET at [250, 255] that hit the replica where timed-out write c1-2 landed
        {
            "phase": "measure",
            "op": "GET",
            "key": "user0",
            "start_ms": 250.0,
            "end_ms": 255.0,
            "ok": 1,
            "error": "",
            "num_versions": 1,
            "write_ids": "c1-2",
        },
    ]

    stats = analyze_staleness(rows, assumed_loaded=True)
    assert stats["reads_evaluated"] == 2
    assert stats["fresh_reads"] == 1
    assert stats["stale_reads"] == 1
    assert stats["stale_read_rate"] == 0.5
    assert stats["timed_out_writes"] == 1
    assert stats["reads_of_timed_out_writes"] == 1


async def test_serialized_writes_produce_non_overlapping_intervals_per_key():
    cfg = make_config(5, N=3, R=2, W=2)
    nodes = {nid: Node(nid, cfg) for nid in cfg.node_ids}
    for n in nodes.values():
        await n.start()
    try:
        # Use a tiny keyspace (5 keys) with 8 concurrent clients and Workload A (50% PUTs)
        # so many clients contend on the same keys.
        spec = RunSpec(
            workload="A",
            dist="uniform",
            clients=8,
            ops=200,
            num_keys=5,
            seed=1,
            serialize_key_writes=True,
        )
        res = await run_load(cfg, spec)
        # Verify that for every key, PUT intervals [start_ms, end_ms] never overlap
        for k in {r["key"] for r in res.rows}:
            puts = sorted(
                [r for r in res.rows if r["op"] == "PUT" and r["key"] == k],
                key=lambda r: (r["start_ms"], r["end_ms"]),
            )
            for prev, curr in zip(puts, puts[1:]):
                assert curr["start_ms"] >= prev["end_ms"] - 1e-6
        # With R=2, W=2, N=3 and no faults, stale reads of confirmed writes must be 0
        assert res.meta["summary"]["stale_reads"] == 0
    finally:
        for n in nodes.values():
            await n.stop()
