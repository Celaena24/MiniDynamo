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

Override the quorum or virtual-node settings without editing the config:

```bash
.venv/bin/python -m minidynamo.cluster --config configs/cluster5.json --nrw 3,1,3 --vnodes 128
```

In another terminal:

```bash
.venv/bin/python -m minidynamo.client --config configs/cluster5.json --node n1 put mykey hello
.venv/bin/python -m minidynamo.client --config configs/cluster5.json --node n1 get mykey
```

## Load generator

YCSB Workload A (50% read / 50% update) or B (95% / 5%), over 10,000 keys with 1 KB values,
Zipfian (θ = 0.99) or uniform key popularity, closed-loop concurrent clients, fixed seeds.

Start a cluster with the given quorum, run, and tear it down:

```bash
.venv/bin/python -m loadgen.run --config configs/cluster5.json --start-cluster --nrw 3,2,2 \
    --workload A --dist zipf --clients 16 --ops 20000 --seed 1
```

Or `--duration 30 --warmup 5` for a timed run. Without `--start-cluster` it uses an already
running cluster. Output goes to `results/<run_id>.csv` (one row per request) plus
`results/<run_id>.meta.json` (parameters, cluster settings, git commit, p50/p99 summary).

CSV columns: `run_id, client_id, seq, phase, op, key, coordinator, start_ms, end_ms, latency_ms,
ok, error, n, r, w, acks, num_versions, write_ids`. Every PUT value begins with a unique write id
(`c<client>-<seq>`, or `load-<i>` from the initial load), and GET rows list the write ids they
got back, so stale reads can be computed from the CSV.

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
| `minidynamo/ring.py` | Consistent hash ring with virtual nodes, preference lists, ownership |
| `minidynamo/node.py` | Node server, quorum coordinator, replica handlers, node-to-node `rpc()` with timeouts |
| `minidynamo/client.py` | Async client + CLI |
| `minidynamo/cluster.py` | Start/stop/kill node subprocesses |
| `loadgen/workload.py` | Zipfian/uniform key samplers, YCSB A/B op streams, 1 KB values |
| `loadgen/run.py` | Concurrent closed-loop runner, CSV + metadata output |
