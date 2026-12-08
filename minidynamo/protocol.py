"""Wire protocol: length-prefixed JSON frames over TCP.

Each frame is a 4-byte big-endian unsigned length followed by that many bytes
of UTF-8 encoded JSON. Every request carries an ``id`` that the response echoes.
"""

from __future__ import annotations

import asyncio
import json
import struct
from typing import Any

HEADER = struct.Struct(">I")
MAX_FRAME_BYTES = 16 * 1024 * 1024

# Client-facing message types (handled by the coordinator path).
GET = "GET"
PUT = "PUT"
PING = "PING"
# Control message types (handled by the node for fault injection).
FAULT = "FAULT"
# Internal node-to-node message types (handled by the replica path).
REPLICA_GET = "REPLICA_GET"
REPLICA_PUT = "REPLICA_PUT"

# Error codes.
TIMEOUT = "TIMEOUT"
UNREACHABLE = "UNREACHABLE"
QUORUM_NOT_MET = "QUORUM_NOT_MET"
NOT_FOUND = "NOT_FOUND"
BAD_REQUEST = "BAD_REQUEST"
INTERNAL = "INTERNAL"

Message = dict[str, Any]


class ProtocolError(Exception):
    """A frame was read in full but its body is not a valid message.

    The stream is still aligned on a frame boundary, so the connection can
    keep being used.
    """


class FrameTooLargeError(ProtocolError):
    """The length header exceeds MAX_FRAME_BYTES. The stream is no longer usable."""


def encode(msg: Message) -> bytes:
    body = json.dumps(msg, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    if len(body) > MAX_FRAME_BYTES:
        raise FrameTooLargeError(f"message is {len(body)} bytes, max {MAX_FRAME_BYTES}")
    return HEADER.pack(len(body)) + body


async def read_message(reader: asyncio.StreamReader) -> Message | None:
    """Read one message. Returns None on a clean EOF between frames.

    Raises asyncio.IncompleteReadError if the peer disconnects mid-frame.
    """
    try:
        header = await reader.readexactly(HEADER.size)
    except asyncio.IncompleteReadError as e:
        if not e.partial:
            return None
        raise
    (length,) = HEADER.unpack(header)
    if length > MAX_FRAME_BYTES:
        raise FrameTooLargeError(f"frame of {length} bytes exceeds max {MAX_FRAME_BYTES}")
    body = await reader.readexactly(length)
    try:
        msg = json.loads(body.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as e:
        raise ProtocolError(f"invalid JSON body: {e}") from e
    if not isinstance(msg, dict):
        raise ProtocolError("message must be a JSON object")
    return msg


async def write_message(writer: asyncio.StreamWriter, msg: Message) -> None:
    writer.write(encode(msg))
    await writer.drain()


def ok_response(msg_id: Any, **fields: Any) -> Message:
    return {"id": msg_id, "ok": True, **fields}


def error_response(msg_id: Any, code: str, detail: str | None = None, **fields: Any) -> Message:
    resp: Message = {"id": msg_id, "ok": False, "error": code, **fields}
    if detail:
        resp["detail"] = detail
    return resp
