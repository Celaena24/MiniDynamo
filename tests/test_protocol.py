import asyncio
import json

import pytest

from minidynamo import protocol as P


def reader_with(data: bytes, eof: bool = True) -> asyncio.StreamReader:
    r = asyncio.StreamReader()
    r.feed_data(data)
    if eof:
        r.feed_eof()
    return r


async def test_roundtrip_1kb_and_unicode():
    msgs = [
        {"type": "PUT", "id": "c-1", "key": "user1", "value": "x" * 1024},
        {"type": "PUT", "id": "c-2", "key": "ключ", "value": "naïve ☃\n\"quoted\""},
    ]
    r = reader_with(b"".join(P.encode(m) for m in msgs))
    assert await P.read_message(r) == msgs[0]
    assert await P.read_message(r) == msgs[1]
    assert await P.read_message(r) is None  # clean EOF


async def test_bad_json_keeps_stream_aligned():
    body = b"{not json"
    data = P.HEADER.pack(len(body)) + body + P.encode({"id": 1})
    r = reader_with(data)
    with pytest.raises(P.ProtocolError):
        await P.read_message(r)
    assert await P.read_message(r) == {"id": 1}


async def test_non_object_rejected():
    body = json.dumps([1, 2]).encode()
    with pytest.raises(P.ProtocolError):
        await P.read_message(reader_with(P.HEADER.pack(len(body)) + body))


async def test_frame_too_large():
    with pytest.raises(P.FrameTooLargeError):
        await P.read_message(reader_with(P.HEADER.pack(P.MAX_FRAME_BYTES + 1)))


async def test_eof_mid_frame():
    frame = P.encode({"id": 1, "value": "abc"})
    with pytest.raises(asyncio.IncompleteReadError):
        await P.read_message(reader_with(frame[:-2]))
