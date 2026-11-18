"""A MiniDynamo node: an asyncio TCP server with in-memory storage.

Every node can act as a coordinator (client-facing GET/PUT) and as a replica
(internal REPLICA_GET/REPLICA_PUT). In milestone 1 the coordinator path serves
from local storage; milestone 2 adds ring lookup and quorum replication on top
of ``rpc()``.

Run one node:
    python -m minidynamo.node --id n1 --config configs/cluster5.json
"""

from __future__ import annotations

import argparse
import asyncio
import itertools
import logging
import signal
from collections import defaultdict
from typing import Any, Awaitable, Callable

from . import protocol as P
from .config import ClusterConfig
from .storage import Storage, Versioned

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


class Node:
    def __init__(self, node_id: str, config: ClusterConfig, storage: Storage | None = None) -> None:
        self.info = config.node(node_id)
        self.node_id = node_id
        self.config = config
        self.storage = storage or Storage()

        # Failure-injection hooks (driven by the controller later). Both are
        # applied to *outgoing* RPCs from this node.
        #   delays[peer]  -> seconds of extra latency before sending
        #   blocked       -> peers whose messages are silently dropped (partition)
        self.delays: dict[str, float] = {}
        self.blocked: set[str] = set()

        self._server: asyncio.Server | None = None
        self._client_writers: set[asyncio.StreamWriter] = set()
        self._pool: dict[str, list[Connection]] = defaultdict(list)
        self._rpc_ids = itertools.count(1)
        self._version_counter = itertools.count(1)
        self._handlers: dict[str, Handler] = {
            P.PING: self._handle_ping,
            P.GET: self._handle_get,
            P.PUT: self._handle_put,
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
        return P.ok_response(msg.get("id"), node=self.node_id)

    async def _handle_get(self, msg: P.Message) -> P.Message:
        # Milestone 1: serve from local storage. Milestone 2 replaces this with
        # a quorum read across the key's preference list.
        key = _require_str(msg, "key")
        values = self.storage.get(key)
        if not values:
            return P.error_response(msg.get("id"), P.NOT_FOUND, acks=1)
        return P.ok_response(msg.get("id"), values=[v.to_dict() for v in values], acks=1)

    async def _handle_put(self, msg: P.Message) -> P.Message:
        # Milestone 1: write to local storage. Milestone 2 replaces this with a
        # quorum write across the key's preference list.
        key = _require_str(msg, "key")
        value = msg.get("value")
        if not isinstance(value, str):
            raise BadRequest("'value' must be a string")
        item = Versioned(value=value, version=self._new_version())
        self.storage.put(key, item)
        return P.ok_response(msg.get("id"), version=item.version, acks=1)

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
        return P.ok_response(msg.get("id"))

    def _new_version(self) -> dict[str, Any]:
        # Placeholder until vector clocks: (coordinator, per-coordinator counter).
        return {"node": self.node_id, "counter": next(self._version_counter)}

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
    node = Node(args.id, config)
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
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args()
    logging.basicConfig(level=args.log_level, format=f"%(asctime)s [{args.id}] %(levelname)s %(message)s")
    asyncio.run(_amain(args))


if __name__ == "__main__":
    main()
