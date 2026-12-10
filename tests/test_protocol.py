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


def test_encode_rejects_oversized_message(monkeypatch):
    monkeypatch.setattr(P, "MAX_FRAME_BYTES", 64)
    assert len(P.encode({"v": "x" * 10})) <= P.HEADER.size + 64
    with pytest.raises(P.FrameTooLargeError):
        P.encode({"v": "x" * 100})


def test_response_helpers_echo_id_and_omit_empty_detail():
    assert P.ok_response("r-1", node="n1") == {"id": "r-1", "ok": True, "node": "n1"}
    assert P.error_response("r-2", P.TIMEOUT) == {"id": "r-2", "ok": False, "error": P.TIMEOUT}
    err = P.error_response("r-3", P.QUORUM_NOT_MET, "1/2 write acks", acks=1)
    assert err == {"id": "r-3", "ok": False, "error": P.QUORUM_NOT_MET, "detail": "1/2 write acks", "acks": 1}


async def test_eof_mid_frame():
    frame = P.encode({"id": 1, "value": "abc"})
    with pytest.raises(asyncio.IncompleteReadError):
        await P.read_message(reader_with(frame[:-2]))
