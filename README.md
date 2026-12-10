# MiniDynamo

A replicated key-value store inspired by Amazon's Dynamo, built to evaluate consistency, latency, and availability tradeoffs across configurable replication quorums, virtual-node counts, and failure scenarios.

## Features

- **Consistent Hashing with Virtual Nodes (`minidynamo/ring.py`)**: 64-bit MD5 ring (`hash(f"{node_id}#{i}")`), clockwise preference lists of N distinct physical nodes, and token-space ownership analysis.
- **Configurable N/R/W Quorums (`minidynamo/node.py`)**: Parallel replica fanout (`REPLICA_GET` / `REPLICA_PUT`) returning as soon as R read responses or W write acknowledgments arrive, while remaining replicas finish in the background.
- **Vector Clocks & Sibling Conflict Resolution (`minidynamo/storage.py`, `minidynamo/node.py`)**: Per-key vector clocks (`{node_id: counter}`), causal dominance pruning on read and write, concurrent version retention as siblings, and conflict resolution via merged `context` on `PUT`.
- **Failure Injection Controller (`minidynamo/cluster.py`, `minidynamo/node.py`)**: Process crash (`kill` / `stop`), per-link or per-node RPC latency injection (`set_delay` / `delay_node`), and bidirectional network partitions (`partition` / `heal`) via `FAULT` RPCs.
- **Closed-Loop YCSB Load Generator & Stale-Read Analyzer (`loadgen/`)**: YCSB Workload A (50% read / 50% update) and Workload B (95% read / 5% update) over 10,000 keys with 1 KB values, Zipfian (theta = 0.99) and uniform key distributions, per-key write serialization (`serialize_key_writes`), and exact stale-read + timed-out write accounting.

## Setup

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

## Running a Cluster & Client

Start a 5-node cluster in the foreground (`Ctrl-C` to stop):

```bash
.venv/bin/python -m minidynamo.cluster --config configs/cluster5.json --log-dir logs
```

Override the quorum or virtual-node settings without editing the config:

```bash
.venv/bin/python -m minidynamo.cluster --config configs/cluster5.json --nrw 3,1,3 --vnodes 64
```

Interact with any node using the CLI client (including optional vector-clock `--context`):

```bash
.venv/bin/python -m minidynamo.client --config configs/cluster5.json --node n1 put mykey hello
.venv/bin/python -m minidynamo.client --config configs/cluster5.json --node n1 get mykey
.venv/bin/python -m minidynamo.client --config configs/cluster5.json --node n2 put mykey world --context '{"n1": 1}'
```

## Load Generator

Run a single experiment (starting and tearing down a 5-node cluster automatically):

```bash
.venv/bin/python -m loadgen.run --config configs/cluster5.json --start-cluster --nrw 3,2,2 \
    --workload A --dist zipf --clients 16 --ops 5000 --seed 1
```

Output is written to `results/<run_id>.csv` (one row per request) and `results/<run_id>.meta.json` (run parameters, git commit, p50/p99 GET/PUT latencies, throughput, success rate, stale-read rate, and timed-out write counts).

## Reproducible Experiments & Charts

### 1. Key Reassignment When Adding a 6th Node (Consistent Hashing vs. `hash % N`)

```bash
.venv/bin/python -m experiments.reassignment
```

Writes `results/reassignment.csv` and `results/reassignment.json`.

### 2. Virtual Node Load Balance (1, 16, and 64 Virtual Nodes)

```bash
.venv/bin/python -m experiments.vnode_balance
```

Writes `results/vnode_balance.csv` and `results/vnode_balance.json`.

### 3. Full Quorum, Concurrency, Workload & Failure Matrix (3 Seeds per Setting)

Evaluates Workloads A and B across (3,1,1), (3,2,2), and (3,1,3), client counts 1, 4, 8, 16, and 32, Zipfian and uniform distributions, and failure conditions (normal, node termination, RPC delay, bidirectional partition):

```bash
.venv/bin/python -m experiments.run_matrix --config configs/cluster5.json
```

Writes `results/summary_normal.csv`, `results/summary_failures.csv`, and individual run logs in `results/runs/`.

### 4. Generate All Plots

```bash
.venv/bin/python -m experiments.plot_results --results-dir results
```

Generates charts in `results/plots/`:
- `reassignment.png`
- `vnode_balance.png`
- `latency_by_quorum.png`
- `throughput_vs_clients.png`
- `failures_comparison.png`
- `stale_reads.png`

## Experimental Results

All experiments use the 5-node cluster (`configs/cluster5.json`), 10,000 synthetic keys (`user0`..`user9999`) with 1 KB values, and 3 fixed random seeds (`1, 2, 3`) per configuration. Aggregated summary data is stored in `results/*.csv` and `results/*.json`, and plots are saved in `results/plots/`.

### 1. Key Reassignment When Adding a 6th Node (`results/reassignment.csv`)

When scaling from 5 nodes (`n1`..`n5`) to 6 nodes (`n1`..`n6`) over 10,000 keys:
- **Modulo Hashing (`hash(k) % N`)**: Moves **82.75%** of primary keys (8,275 / 10,000, close to the theoretical 5/6 = 83.33%) and reassigns **49.46%** of all N=3 replica slots, shuffling keys between existing nodes.
- **Consistent Hashing (`Ring`)**: Moves **18.61%** (64 vnodes) and **15.39%** (128 vnodes) of primary keys, close to the theoretical minimum of 1/6 = 16.67%, and moves keys **exclusively** to the newly added node `n6`.

![Key Reassignment](results/plots/reassignment.png)

### 2. Load Balance Across Virtual-Node Counts (`results/vnode_balance.csv`)

Evaluating 1, 16, and 64 virtual nodes per physical node on the 5-node cluster (ideal share = 20% = 2,000 primary keys per node). CV is the coefficient of variation (standard deviation divided by mean) across nodes:
- **1 vnode**: Primary key ownership ranges from **842 keys** (`n3`, 8.4%) to **3,295 keys** (`n2`, 33.0%), with a primary-key CV of 0.4195 and a ring token-share standard deviation of 0.0819.
- **16 vnodes**: Primary key ownership tightens to **1,558–2,428 keys**, reducing the CV to 0.1728 and the ring-share standard deviation to 0.0346.
- **64 vnodes**: Primary key ownership converges to **1,661–2,279 keys**, reducing the CV to 0.1031 (uniform request-load CV = 0.1067, ring-share standard deviation = 0.0181). Under skewed Zipfian traffic (theta = 0.99, where the top 1% of keys generate about 53% of requests), virtual nodes still reduce the request-load CV from 0.5479 (1 vnode) to 0.2649 (64 vnodes).

![Virtual Node Load Balance](results/plots/vnode_balance.png)

### 3. Quorum Latency & Concurrency Scaling (`results/summary_normal.csv`)

Comparing the (N, R, W) settings (3,1,1), (3,2,2), and (3,1,3) across YCSB **Workload A** (50% read / 50% update) and **Workload B** (95% read / 5% update) for 1, 4, 8, 16, and 32 concurrent closed-loop clients (3 seeds each):
- **(3,1,1)**: Achieves the lowest median and tail latency and highest peak throughput (**8,072 ops/s** on Workload A and **9,958 ops/s** on Workload B at 16 clients) because the coordinator returns as soon as the fastest replica responds.
- **(3,1,3)**: Keeps `GET` latency matching (3,1,1) (R=1, e.g. `1.20 ms` p50 at 16 clients on Workload A) while `PUT` latency waits for all 3 replicas (W=3, `1.73 ms` p50 on Workload A and `3.69 ms` p50 at 32 clients on Workload B).
- **(3,2,2)**: Requires majority quorum on both reads and writes (R=2, W=2), increasing `GET` and `PUT` p50/p99 latency in exchange for strict quorum intersection (R + W > N) and single-node fault tolerance.

![Latency by Quorum](results/plots/latency_by_quorum.png)

![Throughput vs Clients](results/plots/throughput_vs_clients.png)

### 4. Availability, Tail Latency, Stale Reads & Timed-Out Writes Under Failures (`results/summary_failures.csv`)

Evaluating all three quorum settings under **Normal**, **Node Termination** (`n5` killed via `SIGKILL`), **RPC Delay** (`+45 ms` bidirectional delay on `n5`), and **Bidirectional Partition** (`{n1, n2, n3}` <-> `{n4, n5}`):
- **Node Crash (`n5` dead)**:
  - (3,1,1) and (3,2,2) maintain **100.0% request success rate**.
  - (3,1,3) maintains **97.3% success** on read-heavy Workload B (R=1 reads succeed) but drops to **69.5% success** on update-heavy Workload A because 3/5 = 60% of keys include `n5` in their preference list and fail the W=3 write quorum (**366 failed/timed-out writes** tracked).
- **RPC Delay (`+45 ms` on `n5`)**:
  - All quorums maintain **100.0% success**, with p99 latency rising to **47–60 ms** when requests wait on `n5`.
  - Under (3,1,1), reads hitting `n5` before the delayed background `REPLICA_PUT` completes yield a **2.29% stale-read rate** on Workload A (**0.79%** on Workload B), whereas (3,2,2) and (3,1,3) record **0.0% stale reads**.
- **Bidirectional Network Partition (`{n1, n2, n3}` | `{n4, n5}`)**:
  - (3,1,1) preserves **95.1% availability** across both workloads, trading consistency for availability with a **12.62% stale-read rate** on Workload A (**3.68%** on Workload B).
  - Strict quorums (3,2,2) and (3,1,3) guarantee **0.0% stale reads** of confirmed writes, sacrificing availability (**53.7%** and **52.1%** success on Workload A, with **283** and **548** timed-out/unconfirmed writes tracked separately).

![Availability and Tail Latency Under Failures](results/plots/failures_comparison.png)

![Stale Reads and Timed-Out Writes](results/plots/stale_reads.png)

## Test Cases

Run the automated test suite (**137 test cases** across 12 test modules) with `pytest`:

```bash
.venv/bin/pytest -v
```

| Test Module | Test Cases & Verified Properties |
|---|---|
| `tests/test_protocol.py` | 4-byte big-endian length-prefixed framing, 1 KB and Unicode JSON round-trips, stream alignment recovery after malformed JSON, `FrameTooLargeError` enforcement on both encode and read, response-helper shapes, and mid-frame EOF detection. |
| `tests/test_config.py` | Loading `configs/cluster5.json`, round-trip serialization, validation that 1 <= R, W <= N <= number of nodes, timeout hierarchy (`rpc_timeout_ms < request_timeout_ms`), millisecond-to-second timeout properties, unknown node id lookup, and runtime config overrides. |
| `tests/test_ring.py` | 64-bit MD5 hash stability, deterministic ring construction independent of node order, clockwise wraparound, distinct physical nodes in `preference_list(key, N)`, exactly `vnodes` sorted tokens per node, identical placement after removing and re-adding a node, minimal key movement strictly to `n6` on node addition, and load-balance convergence across virtual-node counts. |
| `tests/test_storage.py` | In-memory `Storage` get/put/overwrite semantics, defensive list copying, and `Versioned` schema validation. |
| `tests/test_vector_clock.py` | Vector clock partial ordering (`equal`, `before`, `after`, `concurrent`), `vc_dominates`, `vc_merge`, `vc_increment`, `vc_normalize` counter validation, rejection of malformed contexts, causal ancestor pruning, three-way sibling retention, concurrent sibling preservation in `Storage.put` and coordinator `GET`, and end-to-end conflict resolution via merged `context` on `PUT`. |
| `tests/test_node_rpc.py` | Single-node `PING`/`GET`/`PUT`, malformed request handling, 16-client concurrent workload, `REPLICA_GET`/`REPLICA_PUT` RPCs, TCP connection pooling and reuse, peer timeout (`TIMEOUT`), unreachable peer fast-fail (`UNREACHABLE`), `FAULT` input validation and `clear`/`unblock` resets, and connection recovery after peer restart. |
| `tests/test_quorum.py` | Preference-list replica placement, coordinator-as-replica local writes, (3,2,2) tolerance of 1 failure and rejection of 2 failures, (3,1,3) read availability under 1 replica failure, (3,3,1) write availability under 1 replica failure, (1,1,1) single-replica failure, cross-coordinator read-your-write under (3,2,2) with a replica down, (3,1,1) survival of 2 failures, blind `PUT` through a restarted coordinator not being lost (vector clock recovery from peers, best-effort when peers are down), non-rollback of unconfirmed writes (`QUORUM_NOT_MET`), fast return under W=1 with background replication, stale reads under R=1, W=1, and causal pruning vs. sibling return under overlapping quorums. |
| `tests/test_cluster.py` & `tests/test_failures.py` | Real 5-node OS subprocess lifecycle (`Cluster`), `SIGKILL` node crash and restart (new writes through the restarted node survive), graceful `SIGTERM` stop and restart, two crashed nodes blocking only the keys they both replicate, runtime `--nrw` overrides, subprocess `FAULT` RPC delay injection (`delay_node`), and bidirectional network partition (`partition`) and recovery (`heal` clearing all fault state on every node). |
| `tests/test_loadgen.py`, `tests/test_stale_reads.py` & `tests/test_experiments.py` | Seeded deterministic YCSB A/B operation streams, Zipfian (theta = 0.99) vs. uniform key distributions, 1 KB value framing with embedded `write_id`, CSV + `.meta.json` output, per-key `asyncio.Lock` non-overlapping write serialization, exact separation of fresh reads, confirmed-write stale reads, and timed-out writes, 6th-node reassignment / vnode balance verification, and sanity checks that the committed `results/` files match the reported claims (modulo vs. consistent hashing movement, decreasing vnode CV, 100% normal-run success, and 0 stale reads for R + W > N). |

## Layout

| Module | Purpose |
|---|---|
| `minidynamo/protocol.py` | Length-prefixed JSON framing, message types (`GET`, `PUT`, `PING`, `FAULT`, `REPLICA_*`), error codes |
| `minidynamo/storage.py` | In-memory versioned store, vector clock comparison/merging, sibling pruning |
| `minidynamo/config.py` | Cluster config (nodes, N/R/W, vnodes, timeouts) |
| `minidynamo/ring.py` | Consistent hash ring with virtual nodes, preference lists, ownership share |
| `minidynamo/node.py` | Node server, quorum coordinator, replica handlers, vector clock context handling, fault injection |
| `minidynamo/client.py` | Async TCP client + CLI |
| `minidynamo/cluster.py` | Subprocess cluster manager and failure controller (`kill`, `delay_node`, `partition`, `heal`) |
| `loadgen/workload.py` | Zipfian/uniform key samplers, YCSB A/B op streams, 1 KB values with embedded `write_id` |
| `loadgen/run.py` | Concurrent closed-loop runner with per-key write serialization, CSV + metadata output |
| `loadgen/analyze.py` | Stale-read and timed-out write analyzer |
| `experiments/reassignment.py` | 5-to-6 node key reassignment evaluation (consistent hashing vs. `hash % N`) |
| `experiments/vnode_balance.py` | Load balance evaluation across 1, 16, and 64 virtual nodes |
| `experiments/run_matrix.py` | Full multi-seed experiment runner for normal and failure scenarios |
| `experiments/plot_results.py` | Matplotlib chart generator for all experiments |

## Use of AI

In accordance with the course Artificial Intelligence Policy, we document our use of generative AI tools on this project:

- **Project Planning & Core Implementation**: We designed the overall system architecture, experimental methodology, and evaluation plan, and wrote the foundational codebase—including the length-prefixed TCP JSON protocol (`minidynamo/protocol.py`), consistent hash ring with virtual nodes (`minidynamo/ring.py`), node server and configurable N/R/W quorum coordinator (`minidynamo/node.py`), cluster subprocess manager (`minidynamo/cluster.py`), YCSB workload generator (`loadgen/workload.py`, `loadgen/run.py`), and core test suite.
- **AI-Assisted Components**: We used an AI coding assistant to help implement and refine portions of the final project goals—specifically extending versioned storage to full vector clocks with sibling detection and merged context resolution (`minidynamo/storage.py`, `minidynamo/node.py`), wiring subprocess `FAULT` control RPCs for RPC delays and bidirectional network partitions (`minidynamo/cluster.py`), building the stale-read and timed-out write analyzer (`loadgen/analyze.py`), and scripting the automated experiment runner and Matplotlib plots (`experiments/`).
- **Verification & Testing**: All AI-assisted code was reviewed, validated against our project specification, and verified using our automated `pytest` and `pytest-asyncio` test suite (`tests/`).
