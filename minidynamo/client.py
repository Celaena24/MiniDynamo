"""Async client for talking to a MiniDynamo node.

One Client holds one TCP connection and sends one request at a time. Use one
Client per concurrent worker (the load generator does this).

CLI:
    python -m minidynamo.client --config configs/cluster5.json --node n1 put mykey hello
    python -m minidynamo.client --config configs/cluster5.json --node n1 get mykey
    python -m minidynamo.client --config configs/cluster5.json --node n1 ping
"""

from __future__ import annotations

import argparse
import asyncio
import itertools
import json
from typing import Any

from . import protocol as P
from .config import ClusterConfig


class Client:
    def __init__(self, host: str, port: int, timeout: float = 2.0, name: str = "client") -> None:
        self.host = host
        self.port = port
        self.timeout = timeout
        self.name = name
        self._conn: tuple[asyncio.StreamReader, asyncio.StreamWriter] | None = None
        self._ids = itertools.count(1)
        self._lock = asyncio.Lock()

    @classmethod
    def for_node(cls, config: ClusterConfig, node_id: str, timeout: float | None = None, name: str = "client") -> "Client":
        node = config.node(node_id)
        # Default: allow the node's full request deadline plus some slack.
        timeout = config.request_timeout + 0.5 if timeout is None else timeout
        return cls(node.host, node.port, timeout=timeout, name=name)

    async def __aenter__(self) -> "Client":
        return self

    async def __aexit__(self, *exc: Any) -> None:
        await self.close()

    async def close(self) -> None:
        if self._conn is not None:
            _, writer = self._conn
            self._conn = None
            writer.close()
            try:
                await writer.wait_closed()
            except (ConnectionError, OSError):
                pass

    def _reset(self) -> None:
        if self._conn is not None:
            self._conn[1].close()
            self._conn = None

    async def request(self, msg: P.Message) -> P.Message:
        """Send a request and return the response. Never raises for network errors."""
        msg = {**msg, "id": f"{self.name}-{next(self._ids)}"}
        async with self._lock:
            try:
                return await asyncio.wait_for(self._roundtrip(msg), self.timeout)
            except TimeoutError:
                self._reset()  # a late response would desync the stream
                return P.error_response(msg["id"], P.TIMEOUT, f"no response within {self.timeout:.3f}s")
            except (OSError, asyncio.IncompleteReadError, P.ProtocolError) as e:
                self._reset()
                return P.error_response(msg["id"], P.UNREACHABLE, repr(e))

    async def _roundtrip(self, msg: P.Message) -> P.Message:
        if self._conn is None:
            self._conn = await asyncio.open_connection(self.host, self.port)
        reader, writer = self._conn
        await P.write_message(writer, msg)
        resp = await P.read_message(reader)
        if resp is None:
            raise ConnectionResetError("server closed the connection")
        return resp

    async def get(self, key: str) -> P.Message:
        return await self.request({"type": P.GET, "key": key})

    async def put(self, key: str, value: str, context: Any = None) -> P.Message:
        return await self.request({"type": P.PUT, "key": key, "value": value, "context": context})

    async def ping(self) -> P.Message:
        return await self.request({"type": P.PING})

    async def fault(
        self,
        *,
        delays: dict[str, float] | None = None,
        block: list[str] | None = None,
        unblock: list[str] | None = None,
        clear: bool = False,
        snapshot_save: bool = False,
        snapshot_restore: bool = False,
    ) -> P.Message:
        msg: P.Message = {"type": P.FAULT}
        if delays is not None:
            msg["delays"] = delays
        if block is not None:
            msg["block"] = block
        if unblock is not None:
            msg["unblock"] = unblock
        if clear:
            msg["clear"] = True
        if snapshot_save:
            msg["snapshot_save"] = True
        if snapshot_restore:
            msg["snapshot_restore"] = True
        return await self.request(msg)


async def _amain(args: argparse.Namespace) -> int:
    config = ClusterConfig.from_file(args.config)
    async with Client.for_node(config, args.node) as client:
        if args.op == "ping":
            resp = await client.ping()
        elif args.op == "get":
            resp = await client.get(args.key)
        else:
            ctx = json.loads(args.context) if args.context else None
            resp = await client.put(args.key, args.value, context=ctx)
    print(json.dumps(resp, indent=2))
    return 0 if resp.get("ok") else 1


def main() -> None:
    parser = argparse.ArgumentParser(description="MiniDynamo client")
    parser.add_argument("--config", required=True)
    parser.add_argument("--node", required=True, help="node id to send the request to")
    sub = parser.add_subparsers(dest="op", required=True)
    sub.add_parser("ping")
    g = sub.add_parser("get")
    g.add_argument("key")
    p = sub.add_parser("put")
    p.add_argument("key")
    p.add_argument("value")
    p.add_argument("--context", default=None, help="optional JSON vector clock context")
    raise SystemExit(asyncio.run(_amain(parser.parse_args())))


if __name__ == "__main__":
    main()
