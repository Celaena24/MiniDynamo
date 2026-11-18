# MiniDynamo

A replicated key-value store inspired by Amazon's Dynamo, built to evaluate consistency, latency, and availability tradeoffs.

Features (planned): consistent hashing with virtual nodes, configurable N/R/W quorums, vector clocks, and failure injection. Each node runs as a separate Python process using asyncio TCP with JSON RPCs and in-memory storage.

## Setup

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

## Running

Start a 5-node cluster (foreground, Ctrl-C to stop):

```bash
.venv/bin/python -m minidynamo.cluster --config configs/cluster5.json --log-dir logs
```

In another terminal:

```bash
.venv/bin/python -m minidynamo.client --config configs/cluster5.json --node n1 put mykey hello
.venv/bin/python -m minidynamo.client --config configs/cluster5.json --node n1 get mykey
```

## Tests

```bash
.venv/bin/pytest
```

## Layout

| Module | Purpose |
|---|---|
| `minidynamo/protocol.py` | Length-prefixed JSON framing, message types, error codes |
| `minidynamo/storage.py` | In-memory versioned key-value store |
| `minidynamo/config.py` | Cluster config (nodes, N/R/W, vnodes, timeouts) |
| `minidynamo/node.py` | Node server, request handlers, node-to-node `rpc()` with timeouts |
| `minidynamo/client.py` | Async client + CLI |
| `minidynamo/cluster.py` | Start/stop/kill node subprocesses |
