"""A MiniDynamo node: an asyncio TCP server with in-memory storage.

Every node can act as a coordinator (client-facing GET/PUT) and as a replica
(internal REPLICA_GET/REPLICA_PUT).

Coordinator path: look up the key's preference list (N distinct nodes) on the
consistent hash ring, send the replica request to all N in parallel, and reply
once W write acks / R read responses arrive. Replicas that have not answered
yet keep going in the background, so a successful write still reaches all
live replicas. A failed write (fewer than W acks) is not rolled back.

Run one node:
    python -m minidynamo.node --id n1 --config configs/cluster5.json
"""

from __future__ import annotations

import argparse
import asyncio
import itertools
import json
import logging
import signal
from collections import defaultdict
from typing import Any, Awaitable, Callable, Iterable

from . import protocol as P
from .config import ClusterConfig
from .ring import Ring
from .storage import (
    Storage,
    VectorClock,
    Versioned,
    prune_versions,
    vc_from_context,
    vc_increment,
    vc_merge,
)

log = logging.getLogger("minidynamo.node")

Connection = tuple[asyncio.StreamReader, asyncio.StreamWriter]
Handler = Callable[[P.Message], Awaitable[P.Message]]


class BadRequest(Exception):
    pass


def _require_str(msg: P.Message, field: str) -> str:
    v = msg.get(field)
    if not isinstance(v, str) or not v:
        raise BadRequest(f"'{field}' must be a non-empty string")
    return v


def _merge_versions(replies: Iterable[list[dict[str, Any]]]) -> list[dict[str, Any]]:
    """Combine versions returned by several replicas, pruning dominated ancestors.

    Uses vector clock comparison to drop causally dominated versions and keep
    only maximal concurrent versions (siblings).
    """
    items: list[Versioned] = []
    for values in replies:
        for v in values:
            items.append(Versioned.from_dict(v))
    return [v.to_dict() for v in prune_versions(items)]


class Node:
    def __init__(
        self, node_id: str, config: ClusterConfig, storage: Storage | None = None, recovering: bool = False
    ) -> None:
        self.info = config.node(node_id)
        self.node_id = node_id
        self.config = config
        self.storage = storage or Storage()
        self.ring = Ring(config.node_ids, config.vnodes)
        # Set when this process replaces an earlier incarnation of the node, whose
        # vector clock counters other replicas may still hold.
        self.recovering = recovering

        # Failure-injection hooks (driven by the controller later). Both are
        # applied to *outgoing* RPCs from this node.
        #   delays[peer]  -> seconds of extra latency before sending
        #   blocked       -> peers whose messages are silently dropped (partition)
        self.delays: dict[str, float] = {}
        self.blocked: set[str] = set()

        self._server: asyncio.Server | None = None
        self._client_writers: set[asyncio.StreamWriter] = set()
        self._pool: dict[str, list[Connection]] = defaultdict(list)
        # Replica requests still running after the coordinator already replied.
        self._background: set[asyncio.Task[Any]] = set()
        self._rpc_ids = itertools.count(1)
        self._clocks: dict[str, VectorClock] = defaultdict(dict)
        self._snapshot: dict[str, list[Versioned]] = {}
        self._clock_snapshot: dict[str, VectorClock] = {}
        self._handlers: dict[str, Handler] = {
            P.PING: self._handle_ping,
            P.GET: self._handle_get,
            P.PUT: self._handle_put,
            P.FAULT: self._handle_fault,
            P.REPLICA_GET: self._handle_replica_get,
            P.REPLICA_PUT: self._handle_replica_put,
        }

    # ------------------------------------------------------------------ server

    async def start(self) -> None:
        self._server = await asyncio.start_server(self._serve_connection, self.info.host, self.info.port)
        log.info("%s listening on %s:%d", self.node_id, self.info.host, self.info.port)

    async def stop(self) -> None:
        if self._server is not None:
            self._server.close()
        for t in list(self._background):
            t.cancel()
        for w in list(self._client_writers):
            w.close()
        for conns in self._pool.values():
            for _, w in conns:
                w.close()
        self._pool.clear()
        if self._server is not None:
            await self._server.wait_closed()
            self._server = None

    async def _serve_connection(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        self._client_writers.add(writer)
        try:
            while True:
                try:
                    msg = await P.read_message(reader)
                except P.FrameTooLargeError as e:
                    await P.write_message(writer, P.error_response(None, P.BAD_REQUEST, str(e)))
                    break
                except P.ProtocolError as e:
                    await P.write_message(writer, P.error_response(None, P.BAD_REQUEST, str(e)))
                    continue
                if msg is None:
                    break
                await P.write_message(writer, await self.handle(msg))
        except (ConnectionError, asyncio.IncompleteReadError):
            pass
        finally:
            self._client_writers.discard(writer)
            writer.close()

    async def handle(self, msg: P.Message) -> P.Message:
        """Dispatch one request and always return a response (never raises)."""
        msg_id = msg.get("id")
        handler = self._handlers.get(msg.get("type"))  # type: ignore[arg-type]
        if handler is None:
            return P.error_response(msg_id, P.BAD_REQUEST, f"unknown message type {msg.get('type')!r}")
        try:
            return await asyncio.wait_for(handler(msg), self.config.request_timeout)
        except TimeoutError:
            return P.error_response(msg_id, P.TIMEOUT, "request deadline exceeded")
        except BadRequest as e:
            return P.error_response(msg_id, P.BAD_REQUEST, str(e))
        except Exception as e:
            log.exception("%s: error handling %r", self.node_id, msg.get("type"))
            return P.error_response(msg_id, P.INTERNAL, repr(e))

    # ---------------------------------------------------------------- handlers

    async def _handle_ping(self, msg: P.Message) -> P.Message:
        c = self.config
        return P.ok_response(msg.get("id"), node=self.node_id, N=c.N, R=c.R, W=c.W, vnodes=c.vnodes)

    async def _handle_fault(self, msg: P.Message) -> P.Message:
        if msg.get("clear"):
            self.delays.clear()
            self.blocked.clear()
        delays = msg.get("delays")
        if delays is not None:
            if not isinstance(delays, dict):
                raise BadRequest("'delays' must be a dict mapping peer_id -> seconds")
            for peer, val in delays.items():
                if not isinstance(peer, str) or isinstance(val, bool) or not isinstance(val, (int, float)) or val < 0:
                    raise BadRequest("invalid delay entry")
                if val == 0:
                    self.delays.pop(peer, None)
                else:
                    self.delays[peer] = float(val)
        block = msg.get("block")
        if block is not None:
            if not isinstance(block, list) or not all(isinstance(p, str) for p in block):
                raise BadRequest("'block' must be a list of peer ids")
            for peer in block:
                self.blocked.add(peer)
                for _, w in self._pool.pop(peer, ()):
                    w.close()
        unblock = msg.get("unblock")
        if unblock is not None:
            if not isinstance(unblock, list) or not all(isinstance(p, str) for p in unblock):
                raise BadRequest("'unblock' must be a list of peer ids")
            for peer in unblock:
                self.blocked.discard(peer)
        if msg.get("snapshot_save"):
            self._snapshot = {k: list(v) for k, v in self.storage._data.items()}
            self._clock_snapshot = {k: dict(v) for k, v in self._clocks.items()}
        if msg.get("snapshot_restore"):
            self.storage._data = {k: list(v) for k, v in self._snapshot.items()}
            self._clocks = defaultdict(dict, {k: dict(v) for k, v in self._clock_snapshot.items()})
        return P.ok_response(
            msg.get("id"),
            node=self.node_id,
            delays=dict(self.delays),
            blocked=sorted(self.blocked),
        )

    async def _handle_get(self, msg: P.Message) -> P.Message:
        key = _require_str(msg, "key")
        replicas = self.ring.preference_list(key, self.config.N)
        ok, _ = await self._quorum(replicas, {"type": P.REPLICA_GET, "key": key}, self.config.R)
        acks = len(ok)
        if acks < self.config.R:
            return P.error_response(msg.get("id"), P.QUORUM_NOT_MET, f"{acks}/{self.config.R} read responses", acks=acks, replicas=replicas)
        values = _merge_versions(resp["values"] for resp in ok.values())
        if not values:
            return P.error_response(msg.get("id"), P.NOT_FOUND, acks=acks, replicas=replicas)
        context = vc_merge(v["version"] for v in values)
        self._clocks[key] = vc_merge([self._clocks[key], context])
        return P.ok_response(msg.get("id"), values=values, context=context, acks=acks, replicas=replicas)

    async def _handle_put(self, msg: P.Message) -> P.Message:
        key = _require_str(msg, "key")
        value = msg.get("value")
        if not isinstance(value, str):
            raise BadRequest("'value' must be a string")
        context = msg.get("context")
        if context is None and self.recovering and key not in self._clocks:
            await self._recover_clock(key)
        version = self._new_version(key, context)
        replicas = self.ring.preference_list(key, self.config.N)
        replica_msg = {"type": P.REPLICA_PUT, "key": key, "value": value, "version": version}
        ok, _ = await self._quorum(replicas, replica_msg, self.config.W)
        acks = len(ok)
        if acks < self.config.W:
            return P.error_response(msg.get("id"), P.QUORUM_NOT_MET, f"{acks}/{self.config.W} write acks", acks=acks, replicas=replicas)
        return P.ok_response(msg.get("id"), version=version, acks=acks, replicas=replicas)

    async def _handle_replica_get(self, msg: P.Message) -> P.Message:
        key = _require_str(msg, "key")
        return P.ok_response(msg.get("id"), values=[v.to_dict() for v in self.storage.get(key)])

    async def _handle_replica_put(self, msg: P.Message) -> P.Message:
        key = _require_str(msg, "key")
        try:
            item = Versioned.from_dict({"value": msg.get("value"), "version": msg.get("version")})
        except ValueError as e:
            raise BadRequest(str(e)) from e
        self.storage.put(key, item)
        self._clocks[key] = vc_merge([self._clocks[key], item.version])
        return P.ok_response(msg.get("id"))

    def _new_version(self, key: str, context: Any = None) -> VectorClock:
        if context is not None:
            try:
                base = vc_from_context(context)
            except ValueError as e:
                raise BadRequest(str(e)) from e
            next_counter = max(base.get(self.node_id, 0), self._clocks[key].get(self.node_id, 0)) + 1
            version = dict(base)
            version[self.node_id] = next_counter
            self._clocks[key] = vc_merge([self._clocks[key], version])
            return version

        base = vc_merge([self._clocks[key], *(v.version for v in self.storage.get(key))])
        version = vc_increment(base, self.node_id)
        self._clocks[key] = dict(version)
        return version

    async def _recover_clock(self, key: str) -> None:
        """Learn the key's current clock from the other replicas (best effort).

        Without this, a restarted node would version a blind PUT from empty state,
        and replicas would prune it as dominated by the previous incarnation's writes.
        """
        peers = [r for r in self.ring.preference_list(key, self.config.N) if r != self.node_id]
        clocks: list[VectorClock] = []
        if peers:
            ok, _ = await self._quorum(peers, {"type": P.REPLICA_GET, "key": key}, len(peers))
            clocks = [v["version"] for resp in ok.values() for v in resp.get("values", [])]
        self._clocks[key] = vc_merge([self._clocks[key], *clocks])

    # ------------------------------------------------------------------ quorum

    async def _quorum(
        self, replicas: list[str], msg: P.Message, need: int
    ) -> tuple[dict[str, P.Message], dict[str, P.Message]]:
        """Send ``msg`` to every replica and return as soon as the outcome is known.

        Returns (successes, failures) keyed by node id. Stops waiting once
        ``need`` replicas succeed, or once so many have failed that ``need`` is
        unreachable. Every replica request is bounded by rpc_timeout, so this
        always finishes. Requests still in flight are left to complete in the
        background.
        """
        pending = {asyncio.create_task(self._send_to_replica(r, msg)) for r in replicas}
        ok: dict[str, P.Message] = {}
        failed: dict[str, P.Message] = {}
        try:
            while pending and len(ok) < need and len(failed) <= len(replicas) - need:
                done, pending = await asyncio.wait(pending, return_when=asyncio.FIRST_COMPLETED)
                for task in done:
                    replica, resp = task.result()
                    (ok if resp.get("ok") else failed)[replica] = resp
        finally:
            for task in pending:
                self._background.add(task)
                task.add_done_callback(self._background.discard)
        return ok, failed

    async def _send_to_replica(self, replica: str, msg: P.Message) -> tuple[str, P.Message]:
        if replica == self.node_id:
            # Local replica: handled in-process, no network hop.
            return replica, await self.handle({**msg, "id": f"{self.node_id}-local"})
        return replica, await self.rpc(replica, msg)

    # --------------------------------------------------------------------- rpc

    async def rpc(self, peer_id: str, msg: P.Message, timeout: float | None = None) -> P.Message:
        """Send ``msg`` to another node and return its response.

        Never raises for network problems: a timeout becomes a TIMEOUT error
        response and a connection failure becomes UNREACHABLE, so quorum code
        can treat every outcome as a response.
        """
        timeout = self.config.rpc_timeout if timeout is None else timeout
        msg = {**msg, "id": f"{self.node_id}-{next(self._rpc_ids)}"}
        try:
            return await asyncio.wait_for(self._rpc_once(peer_id, msg), timeout)
        except TimeoutError:
            return P.error_response(msg["id"], P.TIMEOUT, f"no response from {peer_id} within {timeout:.3f}s")
        except (OSError, asyncio.IncompleteReadError, P.ProtocolError) as e:
            return P.error_response(msg["id"], P.UNREACHABLE, f"{peer_id}: {e!r}")

    async def _rpc_once(self, peer_id: str, msg: P.Message) -> P.Message:
        if peer_id in self.blocked:
            # Simulated partition: the message is dropped, so the caller times out.
            await asyncio.Event().wait()
        delay = self.delays.get(peer_id)
        if delay:
            await asyncio.sleep(delay)

        # A pooled connection may have gone stale (peer restarted). If it fails
        # before we get a response, retry once on a fresh connection.
        conn, pooled = await self._acquire(peer_id)
        try:
            return await self._roundtrip(peer_id, conn, msg)
        except (ConnectionError, asyncio.IncompleteReadError):
            if not pooled:
                raise
        conn, _ = await self._acquire(peer_id, fresh=True)
        return await self._roundtrip(peer_id, conn, msg)

    async def _roundtrip(self, peer_id: str, conn: Connection, msg: P.Message) -> P.Message:
        reader, writer = conn
        ok = False
        try:
            await P.write_message(writer, msg)
            resp = await P.read_message(reader)
            if resp is None:
                raise ConnectionResetError(f"{peer_id} closed the connection")
            if resp.get("id") != msg["id"]:
                raise P.ProtocolError(f"response id {resp.get('id')!r} != request id {msg['id']!r}")
            ok = True
            return resp
        finally:
            # On success the connection goes back to the pool. On any failure,
            # including cancellation by a timeout, the stream may hold a late
            # response, so it must not be reused.
            if ok:
                self._pool[peer_id].append(conn)
            else:
                writer.close()

    async def _acquire(self, peer_id: str, fresh: bool = False) -> tuple[Connection, bool]:
        idle = self._pool[peer_id]
        while idle and not fresh:
            conn = idle.pop()
            if not conn[1].is_closing():
                return conn, True
        peer = self.config.node(peer_id)
        conn = await asyncio.wait_for(asyncio.open_connection(peer.host, peer.port), self.config.connect_timeout)
        return conn, False


async def _amain(args: argparse.Namespace) -> None:
    config = ClusterConfig.from_file(args.config)
    node = Node(args.id, config, recovering=args.recovering)
    await node.start()
    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGTERM, signal.SIGINT):
        loop.add_signal_handler(sig, stop.set)
    await stop.wait()
    log.info("%s shutting down", args.id)
    await node.stop()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run one MiniDynamo node")
    parser.add_argument("--id", required=True, help="node id from the config file")
    parser.add_argument("--config", required=True, help="path to cluster config JSON")
    parser.add_argument(
        "--recovering",
        action="store_true",
        help="this node is restarting after a crash; recover vector clocks from peers before blind PUTs",
    )
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args()
    logging.basicConfig(level=args.log_level, format=f"%(asctime)s [{args.id}] %(levelname)s %(message)s")
    asyncio.run(_amain(args))


if __name__ == "__main__":
    main()
