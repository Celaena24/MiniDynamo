"""Closed-loop concurrent load generator with per-request CSV logging.

Against a running cluster:
    python -m loadgen.run --config configs/cluster5.json --workload A --dist zipf \\
        --clients 16 --ops 20000 --seed 1

Or start the cluster too (with quorum overrides) and tear it down afterwards:
    python -m loadgen.run --config configs/cluster5.json --start-cluster --nrw 3,1,1 \\
        --workload B --dist uniform --clients 32 --duration 30 --warmup 5 --seed 1

Writes <out>.csv (one row per request) and <out>.meta.json (run parameters and
a summary). Each client is an asyncio task that issues its next request as soon
as the previous one finishes, so offered load scales with --clients.
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import datetime as dt
import json
import subprocess
import time
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from minidynamo import protocol as P
from minidynamo.client import Client
from minidynamo.cluster import Cluster
from minidynamo.config import ClusterConfig
from minidynamo.storage import VectorClock, vc_merge

from .analyze import analyze_staleness
from .workload import (
    DEFAULT_THETA,
    DISTRIBUTIONS,
    WORKLOADS,
    STREAM_COORD,
    client_rng,
    key_name,
    make_key_dist,
    make_value,
    op_stream,
    write_id_of,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent

CSV_COLUMNS = [
    "run_id",
    "client_id",
    "seq",
    "phase",  # "warmup" or "measure"
    "op",
    "key",
    "coordinator",
    "start_ms",  # request start, ms since the measured run began
    "end_ms",
    "latency_ms",
    "ok",
    "error",
    "n",
    "r",
    "w",
    "acks",
    "num_versions",  # GET: distinct versions returned
    "write_ids",  # PUT: id written; GET: '|'-joined ids of returned values
]


@dataclass
class RunSpec:
    workload: str = "A"
    dist: str = "zipf"
    clients: int = 8
    ops: int | None = 10_000  # total measured+warmup ops across all clients
    duration: float | None = None  # seconds; used instead of ops if set
    warmup: float = 0.0  # seconds at the start whose rows are marked "warmup"
    seed: int = 1
    num_keys: int = 10_000
    value_size: int = 1024
    theta: float = DEFAULT_THETA
    coordinator: str = "random"  # "random" or "round-robin"
    load: bool = True  # PUT every key once before the run
    serialize_key_writes: bool = True  # serialize PUTs per key for exact stale-read tracking
    run_id: str | None = None

    def validate(self) -> None:
        if self.workload not in WORKLOADS:
            raise ValueError(f"workload must be one of {sorted(WORKLOADS)}")
        if self.dist not in DISTRIBUTIONS:
            raise ValueError(f"dist must be one of {DISTRIBUTIONS}")
        if self.clients < 1:
            raise ValueError("clients must be >= 1")
        if (self.ops is None) == (self.duration is None):
            raise ValueError("set exactly one of ops or duration")
        if self.ops is not None and self.ops < 1:
            raise ValueError("ops must be >= 1")
        if self.duration is not None and self.duration <= 0:
            raise ValueError("duration must be positive")
        if self.coordinator not in ("random", "round-robin"):
            raise ValueError("coordinator must be 'random' or 'round-robin'")


@dataclass
class RunResult:
    rows: list[dict[str, Any]]
    meta: dict[str, Any] = field(default_factory=dict)


# ------------------------------------------------------------------ helpers


async def cluster_settings(config: ClusterConfig) -> dict[str, int]:
    """Ask a live node for its actual N/R/W/vnodes (the cluster may run with overrides)."""
    for node_id in config.node_ids:
        async with Client.for_node(config, node_id, timeout=1.0) as c:
            resp = await c.ping()
        if resp.get("ok") and "N" in resp:
            return {k: resp[k] for k in ("N", "R", "W", "vnodes")}
    raise RuntimeError("no node answered PING; is the cluster running?")


def git_commit() -> str | None:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], cwd=PROJECT_ROOT, capture_output=True, text=True, timeout=5
        )
        return out.stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


def split_evenly(total: int, parts: int) -> list[int]:
    base, extra = divmod(total, parts)
    return [base + (1 if i < extra else 0) for i in range(parts)]


def summarize(rows: list[dict[str, Any]], measured_seconds: float, *, assumed_loaded: bool = True) -> dict[str, Any]:
    measured = [r for r in rows if r["phase"] == "measure"]
    summary: dict[str, Any] = {"requests": len(measured)}
    if not measured:
        return summary
    # NOT_FOUND means the quorum was reached and answered, so it counts as a
    # served (successful) request for availability; it is reported separately.
    ok = [r for r in measured if r["ok"] or r["error"] == P.NOT_FOUND]
    summary["success_rate"] = len(ok) / len(measured)
    summary["throughput_ops_s"] = round(len(ok) / measured_seconds, 2) if measured_seconds > 0 else None
    summary["not_found"] = sum(r["error"] == P.NOT_FOUND for r in measured)
    errors: dict[str, int] = {}
    for r in measured:
        if not r["ok"] and r["error"] != P.NOT_FOUND:
            errors[r["error"]] = errors.get(r["error"], 0) + 1
    summary["errors"] = errors
    for op in ("GET", "PUT", "ALL"):
        lat = np.array([r["latency_ms"] for r in ok if op == "ALL" or r["op"] == op])
        if len(lat):
            summary[f"{op.lower()}_p50_ms"] = round(float(np.percentile(lat, 50)), 3)
            summary[f"{op.lower()}_p99_ms"] = round(float(np.percentile(lat, 99)), 3)
    summary.update(analyze_staleness(rows, phase="measure", assumed_loaded=assumed_loaded))
    return summary


# --------------------------------------------------------------- load phase


async def load_keys(
    config: ClusterConfig, spec: RunSpec, key_contexts: dict[str, VectorClock] | None = None
) -> dict[str, int]:
    """PUT every key once so reads during the run find data."""
    node_ids = config.node_ids
    counts = {"ok": 0, "failed": 0}

    async def loader(worker: int, indices: range) -> None:
        rng = client_rng(spec.seed, 10_000 + worker, 1)
        clients: dict[str, Client] = {}
        try:
            for j, i in enumerate(indices):
                node = node_ids[(worker + j) % len(node_ids)]
                c = clients.get(node) or clients.setdefault(node, Client.for_node(config, node, name=f"load{worker}"))
                k = key_name(i)
                resp = await c.put(k, make_value(f"load-{i}", spec.value_size, rng))
                if resp.get("ok"):
                    counts["ok"] += 1
                    if key_contexts is not None and isinstance(resp.get("version"), dict):
                        key_contexts[k] = resp["version"]
                else:
                    counts["failed"] += 1
        finally:
            for c in clients.values():
                await c.close()

    workers = min(spec.clients, spec.num_keys)
    sizes = split_evenly(spec.num_keys, workers)
    starts = np.cumsum([0] + sizes[:-1])
    await asyncio.gather(*(loader(w, range(int(s), int(s) + n)) for w, (s, n) in enumerate(zip(starts, sizes))))
    return counts


# ------------------------------------------------------------- measured run


async def run_load(
    config: ClusterConfig,
    spec: RunSpec,
    *,
    initial_contexts: dict[str, VectorClock] | None = None,
) -> RunResult:
    spec.validate()
    settings = await cluster_settings(config)
    run_id = spec.run_id or (
        f"{spec.workload}_{spec.dist}_c{spec.clients}_n{settings['N']}r{settings['R']}w{settings['W']}_s{spec.seed}"
    )
    started_at = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")

    key_contexts: dict[str, VectorClock] = dict(initial_contexts) if initial_contexts else {}
    load_counts = await load_keys(config, spec, key_contexts) if spec.load else None
    assumed_loaded = spec.load or bool(initial_contexts)
    key_locks: dict[str, asyncio.Lock] = defaultdict(asyncio.Lock)

    keys = make_key_dist(spec.dist, spec.num_keys, spec.seed, spec.theta)
    node_ids = config.node_ids
    per_client = split_evenly(spec.ops, spec.clients) if spec.ops is not None else [None] * spec.clients
    t0 = time.perf_counter()
    deadline = t0 + spec.duration if spec.duration is not None else None
    warmup_end_ms = spec.warmup * 1000
    rows: list[dict[str, Any]] = []

    async def client_task(idx: int, num_ops: int | None) -> None:
        ops = op_stream(spec.workload, keys, spec.seed, idx, spec.value_size)
        coord_rng = client_rng(spec.seed, idx, STREAM_COORD)
        clients: dict[str, Client] = {}
        local_rows: list[dict[str, Any]] = []
        try:
            seq = 0
            while (num_ops is None or seq < num_ops) and (deadline is None or time.perf_counter() < deadline):
                op = next(ops)
                if spec.coordinator == "random":
                    node = node_ids[int(coord_rng.integers(len(node_ids)))]
                else:
                    node = node_ids[(idx + seq) % len(node_ids)]
                c = clients.get(node) or clients.setdefault(node, Client.for_node(config, node, name=f"c{idx}"))

                if op.kind == "GET":
                    start = time.perf_counter()
                    resp = await c.get(op.key)
                    end = time.perf_counter()
                elif spec.serialize_key_writes:
                    async with key_locks[op.key]:
                        ctx = key_contexts.get(op.key)
                        start = time.perf_counter()
                        resp = await c.put(op.key, op.value, context=ctx)  # type: ignore[arg-type]
                        end = time.perf_counter()
                        if resp.get("ok") and isinstance(resp.get("version"), dict):
                            key_contexts[op.key] = vc_merge([key_contexts.get(op.key, {}), resp["version"]])
                else:
                    start = time.perf_counter()
                    resp = await c.put(op.key, op.value)  # type: ignore[arg-type]
                    end = time.perf_counter()

                values = resp.get("values") or []
                if op.kind == "PUT":
                    write_ids = op.write_id
                else:
                    write_ids = "|".join(write_id_of(v["value"]) for v in values)
                start_ms = (start - t0) * 1000
                local_rows.append(
                    {
                        "run_id": run_id,
                        "client_id": idx,
                        "seq": seq,
                        "phase": "warmup" if start_ms < warmup_end_ms else "measure",
                        "op": op.kind,
                        "key": op.key,
                        "coordinator": node,
                        "start_ms": round(start_ms, 3),
                        "end_ms": round((end - t0) * 1000, 3),
                        "latency_ms": round((end - start) * 1000, 3),
                        "ok": 1 if resp.get("ok") else 0,
                        "error": resp.get("error", ""),
                        "n": settings["N"],
                        "r": settings["R"],
                        "w": settings["W"],
                        "acks": resp.get("acks", ""),
                        "num_versions": len(values) if op.kind == "GET" else "",
                        "write_ids": write_ids,
                    }
                )
                seq += 1
        finally:
            for c in clients.values():
                await c.close()
            rows.extend(local_rows)

    await asyncio.gather(*(client_task(i, n) for i, n in enumerate(per_client)))
    elapsed = time.perf_counter() - t0
    rows.sort(key=lambda r: (r["start_ms"], r["client_id"]))

    meta = {
        "run_id": run_id,
        "spec": asdict(spec) | {"run_id": run_id},
        "cluster": settings | {"nodes": node_ids},
        "git_commit": git_commit(),
        "started_at": started_at,
        "elapsed_s": round(elapsed, 3),
        "load_phase": load_counts,
        "summary": summarize(rows, max(0.0, elapsed - spec.warmup), assumed_loaded=assumed_loaded),
    }
    return RunResult(rows=rows, meta=meta)


def write_results(result: RunResult, out: str | Path) -> tuple[Path, Path]:
    csv_path = Path(out)
    if csv_path.suffix != ".csv":
        csv_path = csv_path.with_suffix(".csv")
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(result.rows)
    meta_path = csv_path.with_suffix(".meta.json")
    with open(meta_path, "w") as f:
        json.dump(result.meta, f, indent=2)
    return csv_path, meta_path


# ---------------------------------------------------------------------- CLI


def parse_nrw(s: str) -> dict[str, int]:
    try:
        n, r, w = (int(x) for x in s.split(","))
    except ValueError:
        raise argparse.ArgumentTypeError("--nrw must look like 3,2,2") from None
    return {"N": n, "R": r, "W": w}


async def _amain(args: argparse.Namespace) -> None:
    spec = RunSpec(
        workload=args.workload,
        dist=args.dist,
        clients=args.clients,
        ops=None if args.duration else args.ops,
        duration=args.duration,
        warmup=args.warmup,
        seed=args.seed,
        num_keys=args.num_keys,
        value_size=args.value_size,
        theta=args.theta,
        coordinator=args.coordinator,
        load=not args.skip_load,
        serialize_key_writes=not args.no_serialize_writes,
        run_id=args.run_id,
    )
    overrides = dict(args.nrw or {})
    if args.vnodes:
        overrides["vnodes"] = args.vnodes

    if args.start_cluster:
        log_dir = args.log_dir or PROJECT_ROOT / "logs"
        async with Cluster(args.config, log_dir=log_dir, overrides=overrides) as cluster:
            result = await run_load(cluster.config, spec)
    else:
        if overrides:
            raise SystemExit("--nrw/--vnodes only apply with --start-cluster")
        result = await run_load(ClusterConfig.from_file(args.config), spec)

    out = args.out or PROJECT_ROOT / "results" / f"{result.meta['run_id']}.csv"
    csv_path, meta_path = write_results(result, out)
    print(json.dumps(result.meta["summary"], indent=2))
    print(f"wrote {csv_path} and {meta_path}")


def main() -> None:
    p = argparse.ArgumentParser(description="MiniDynamo load generator")
    p.add_argument("--config", required=True, help="cluster config JSON")
    p.add_argument("--workload", choices=sorted(WORKLOADS), default="A", help="A: 50/50 read/update, B: 95/5")
    p.add_argument("--dist", choices=DISTRIBUTIONS, default="zipf")
    p.add_argument("--clients", type=int, default=8, help="concurrent closed-loop clients")
    p.add_argument("--ops", type=int, default=10_000, help="total operations (ignored with --duration)")
    p.add_argument("--duration", type=float, default=None, help="run for this many seconds instead of --ops")
    p.add_argument("--warmup", type=float, default=0.0, help="seconds at the start to mark as warmup")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--num-keys", type=int, default=10_000)
    p.add_argument("--value-size", type=int, default=1024)
    p.add_argument("--theta", type=float, default=DEFAULT_THETA, help="Zipfian constant")
    p.add_argument("--coordinator", choices=["random", "round-robin"], default="random")
    p.add_argument("--skip-load", action="store_true", help="don't PUT every key before the run")
    p.add_argument("--no-serialize-writes", action="store_true", help="disable per-key write lock")
    p.add_argument("--run-id", default=None)
    p.add_argument("--out", default=None, help="CSV path (default results/<run_id>.csv)")
    p.add_argument("--start-cluster", action="store_true", help="launch the cluster for this run")
    p.add_argument("--nrw", type=parse_nrw, default=None, help="with --start-cluster: override N,R,W")
    p.add_argument("--vnodes", type=int, default=None, help="with --start-cluster: override vnodes")
    p.add_argument("--log-dir", default=None, help="with --start-cluster: node log directory (default logs/)")
    asyncio.run(_amain(p.parse_args()))


if __name__ == "__main__":
    main()
