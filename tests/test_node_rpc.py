"""Single-node GET/PUT, request validation, and node-to-node RPC timeouts."""

import asyncio
import time

from conftest import free_ports, make_config

from minidynamo import protocol as P
from minidynamo.client import Client
from minidynamo.node import Node


def client_for(node: Node, **kw) -> Client:
    return Client.for_node(node.config, node.node_id, **kw)


async def test_ping(nodes):
    async with client_for(nodes["n1"]) as c:
        resp = await c.ping()
    assert resp["ok"] and resp["node"] == "n1"


async def test_put_then_get(nodes):
    async with client_for(nodes["n1"]) as c:
        put = await c.put("user1", "x" * 1024)
        assert put["ok"], put
        assert put["version"] == {"n1": 1}
        get = await c.get("user1")
    assert get["ok"]
    assert [v["value"] for v in get["values"]] == ["x" * 1024]
    assert get["values"][0]["version"] == put["version"]
    assert get["context"] == {"n1": 1}


async def test_overwrite_bumps_version(nodes):
    async with client_for(nodes["n1"]) as c:
        v1 = (await c.put("k", "a"))["version"]["n1"]
        v2 = (await c.put("k", "b"))["version"]["n1"]
        get = await c.get("k")
    assert v2 > v1
    assert [v["value"] for v in get["values"]] == ["b"]


async def test_get_missing(nodes):
    async with client_for(nodes["n1"]) as c:
        resp = await c.get("nope")
    assert not resp["ok"] and resp["error"] == P.NOT_FOUND


async def test_bad_requests(nodes):
    async with client_for(nodes["n1"]) as c:
        assert (await c.request({"type": "NOPE"}))["error"] == P.BAD_REQUEST
        assert (await c.request({"type": P.GET}))["error"] == P.BAD_REQUEST
        assert (await c.request({"type": P.PUT, "key": "k", "value": 5}))["error"] == P.BAD_REQUEST
        # Connection is still usable after errors.
        assert (await c.ping())["ok"]


async def test_malformed_frame_does_not_kill_connection(nodes):
    info = nodes["n1"].info
    reader, writer = await asyncio.open_connection(info.host, info.port)
    body = b"{garbage"
    writer.write(P.HEADER.pack(len(body)) + body)
    await writer.drain()
    assert (await P.read_message(reader))["error"] == P.BAD_REQUEST
    await P.write_message(writer, {"type": P.PING, "id": "x"})
    assert (await P.read_message(reader))["ok"]
    writer.close()


async def test_concurrent_clients(nodes):
    async def worker(i: int) -> None:
        async with client_for(nodes["n1"], name=f"c{i}") as c:
            for j in range(20):
                assert (await c.put(f"k{i}-{j}", f"v{i}-{j}"))["ok"]
            for j in range(20):
                assert (await c.get(f"k{i}-{j}"))["values"][0]["value"] == f"v{i}-{j}"

    await asyncio.gather(*(worker(i) for i in range(16)))
    assert len(nodes["n1"].storage) == 16 * 20


async def test_replica_put_get_via_rpc(nodes):
    n1, n2 = nodes["n1"], nodes["n2"]
    resp = await n1.rpc("n2", {"type": P.REPLICA_PUT, "key": "k", "value": "v", "version": {"n1": 1}})
    assert resp["ok"], resp
    assert n2.storage.get("k")[0].value == "v"
    resp = await n1.rpc("n2", {"type": P.REPLICA_GET, "key": "k"})
    assert resp["values"] == [{"value": "v", "version": {"n1": 1}}]
    # Missing key on a replica is an empty list, not an error.
    assert (await n1.rpc("n2", {"type": P.REPLICA_GET, "key": "nope"}))["values"] == []


async def test_rpc_reuses_connections(nodes):
    n1 = nodes["n1"]
    for _ in range(5):
        assert (await n1.rpc("n2", {"type": P.PING}))["ok"]
    assert len(n1._pool["n2"]) == 1


async def test_rpc_concurrent_to_same_peer(nodes):
    n1 = nodes["n1"]
    resps = await asyncio.gather(*(n1.rpc("n2", {"type": P.PING}) for _ in range(50)))
    assert all(r["ok"] for r in resps)


async def hanging_server(port: int) -> asyncio.Server:
    """Accepts connections and reads requests but never replies."""
    async def handle(reader, writer):
        await reader.read()  # until the client gives up and closes
        writer.close()
    return await asyncio.start_server(handle, "127.0.0.1", port)


async def test_rpc_times_out_on_unresponsive_peer():
    cfg = make_config(2, rpc_timeout_ms=200)
    n1 = Node("n1", cfg)
    await n1.start()
    server = await hanging_server(cfg.node("n2").port)
    try:
        t0 = time.monotonic()
        resp = await n1.rpc("n2", {"type": P.PING})
        elapsed = time.monotonic() - t0
        assert resp["error"] == P.TIMEOUT
        assert 0.18 <= elapsed < 0.5
        assert not n1._pool["n2"]  # timed-out connection is not reused
    finally:
        server.close()
        await n1.stop()


async def test_rpc_to_down_peer_is_unreachable_fast():
    cfg = make_config(2)
    n1 = Node("n1", cfg)
    await n1.start()  # n2 never started
    try:
        t0 = time.monotonic()
        resp = await n1.rpc("n2", {"type": P.PING})
        assert resp["error"] == P.UNREACHABLE
        assert time.monotonic() - t0 < 0.2
    finally:
        await n1.stop()


async def test_rpc_recovers_after_peer_restart():
    cfg = make_config(2)
    n1, n2 = Node("n1", cfg), Node("n2", cfg)
    await n1.start()
    await n2.start()
    try:
        assert (await n1.rpc("n2", {"type": P.PING}))["ok"]
        await n2.stop()
        assert (await n1.rpc("n2", {"type": P.PING}))["error"] == P.UNREACHABLE
        n2 = Node("n2", cfg)
        await n2.start()
        assert (await n1.rpc("n2", {"type": P.PING}))["ok"]
    finally:
        await n1.stop()
        await n2.stop()


async def test_injected_delay_causes_timeout(nodes):
    n1 = nodes["n1"]
    n1.delays["n2"] = 0.5  # rpc_timeout is 0.3s
    assert (await n1.rpc("n2", {"type": P.PING}))["error"] == P.TIMEOUT
    n1.delays["n2"] = 0.05
    assert (await n1.rpc("n2", {"type": P.PING}))["ok"]


async def test_blocked_peer_times_out(nodes):
    n1 = nodes["n1"]
    n1.blocked.add("n2")
    assert (await n1.rpc("n2", {"type": P.PING}, timeout=0.1))["error"] == P.TIMEOUT
    assert (await n1.rpc("n3", {"type": P.PING}))["ok"]


async def test_fault_rejects_invalid_entries(nodes):
    async with client_for(nodes["n1"]) as c:
        for bad in (
            {"delays": {"n2": -1}},
            {"delays": {"n2": True}},
            {"delays": ["n2"]},
            {"block": "n2"},
            {"unblock": [2]},
        ):
            resp = await c.request({"type": P.FAULT, **bad})
            assert resp["error"] == P.BAD_REQUEST, bad
        assert nodes["n1"].delays == {} and nodes["n1"].blocked == set()


async def test_fault_clear_resets_delays_and_blocks(nodes):
    async with client_for(nodes["n1"]) as c:
        state = await c.fault(delays={"n2": 0.2, "n3": 0.1}, block=["n3"])
        assert state["delays"] == {"n2": 0.2, "n3": 0.1} and state["blocked"] == ["n3"]
        state = await c.fault(delays={"n3": 0}, unblock=["n3"])
        assert state["delays"] == {"n2": 0.2} and state["blocked"] == []
        await c.fault(block=["n2"])
        state = await c.fault(clear=True)
    assert state["delays"] == {} and state["blocked"] == []
    assert (await nodes["n1"].rpc("n2", {"type": P.PING}))["ok"]


async def test_client_times_out_on_unresponsive_server():
    (port,) = free_ports(1)
    server = await hanging_server(port)
    try:
        async with Client("127.0.0.1", port, timeout=0.2) as c:
            t0 = time.monotonic()
            resp = await c.ping()
            assert resp["error"] == P.TIMEOUT
            assert time.monotonic() - t0 < 0.5
    finally:
        server.close()


async def test_client_reconnects_after_server_restart():
    cfg = make_config(1, N=1)
    n1 = Node("n1", cfg)
    await n1.start()
    c = Client.for_node(cfg, "n1")
    try:
        assert (await c.ping())["ok"]
        await n1.stop()
        assert not (await c.ping())["ok"]
        n1 = Node("n1", cfg)
        await n1.start()
        assert (await c.ping())["ok"]
    finally:
        await c.close()
        await n1.stop()


async def test_request_deadline():
    cfg = make_config(1, N=1, rpc_timeout_ms=50, request_timeout_ms=100)
    n1 = Node("n1", cfg)

    async def slow(msg):
        await asyncio.sleep(1)
        return P.ok_response(msg["id"])

    n1._handlers[P.PING] = slow
    resp = await n1.handle({"type": P.PING, "id": 1})
    assert resp["error"] == P.TIMEOUT
