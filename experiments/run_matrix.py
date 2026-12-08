"""Run the full MiniDynamo evaluation matrix (Midterm + Final Goals).

Evaluates:
  1. Key reassignment when adding a 6th node (consistent hashing vs hash % N).
  2. Virtual node load balance across 1, 16, and 64 vnodes.
  3. Workloads A (50/50) and B (95/5) across quorum settings (3,1,1), (3,2,2), (3,1,3),
     multiple client counts (1, 4, 8, 16, 32), Zipfian and Uniform key distributions,
     and 3 fixed seeds per configuration over 10,000 keys with 1 KB values.
  4. Normal and failure conditions (node termination, RPC delay, bidirectional partition),
     reporting p50/p99 latency, throughput, stale-read rate, timed-out writes, and
     request success rate.

Usage:
    python -m experiments.run_matrix --config configs/cluster5.json
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import statistics
from pathlib import Path
from typing import Any

from loadgen.run import RunSpec, load_keys, run_load, write_results
from minidynamo.cluster import Cluster
from minidynamo.config import ClusterConfig

from .reassignment import evaluate_reassignment, save_reassignment
from .vnode_balance import evaluate_vnode_balance, save_vnode_balance

PROJECT_ROOT = Path(__file__).resolve().parent.parent

QUORUMS: tuple[tuple[int, int, int], ...] = (
    (3, 1, 1),
    (3, 2, 2),
    (3, 1, 3),
)
WORKLOADS: tuple[str, ...] = ("A", "B")
SEEDS: tuple[int, ...] = (1, 2, 3)


def _without_node(config: ClusterConfig, dead_node: str) -> ClusterConfig:
    """Return a client-routing config that only sends client requests to live coordinators."""
    live = tuple(n for n in config.nodes if n.id != dead_node)
    return ClusterConfig(
        nodes=live,
        N=min(config.N, len(live)),
        R=min(config.R, len(live)),
        W=min(config.W, len(live)),
        vnodes=config.vnodes,
        connect_timeout_ms=config.connect_timeout_ms,
        rpc_timeout_ms=config.rpc_timeout_ms,
        request_timeout_ms=config.request_timeout_ms,
    )


def aggregate_runs(run_metas: list[dict[str, Any]], group_fields: dict[str, Any]) -> dict[str, Any]:
    """Aggregate metrics (mean and stdev) across the 3 seed repetitions."""
    summaries = [m["summary"] for m in run_metas]

    def vals(key: str) -> list[float]:
        return [float(s[key]) for s in summaries if s.get(key) is not None]

    def mean_sd(key: str) -> tuple[float | None, float | None]:
        v = vals(key)
        if not v:
            return None, None
        return round(statistics.mean(v), 4), round(statistics.pstdev(v), 4)

    row: dict[str, Any] = dict(group_fields)
    row["seeds"] = len(run_metas)
    for metric in (
        "success_rate",
        "throughput_ops_s",
        "all_p50_ms",
        "all_p99_ms",
        "get_p50_ms",
        "get_p99_ms",
        "put_p50_ms",
        "put_p99_ms",
        "stale_read_rate",
    ):
        m, sd = mean_sd(metric)
        row[f"{metric}_mean"] = m
        row[f"{metric}_sd"] = sd

    for count_key in (
        "requests",
        "reads_evaluated",
        "stale_reads",
        "sibling_reads",
        "timed_out_writes",
        "failed_writes",
        "reads_of_timed_out_writes",
    ):
        v = [int(s.get(count_key, 0)) for s in summaries]
        row[f"{count_key}_total"] = sum(v)
        row[f"{count_key}_mean"] = round(statistics.mean(v), 2) if v else 0.0

    return row


async def run_normal_matrix(
    config_path: Path,
    out_dir: Path,
    *,
    client_counts: tuple[int, ...],
    num_keys: int,
    ops_per_run: int,
    seeds: tuple[int, ...],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Evaluate Workloads A & B across quorums, client counts, distributions, and seeds."""
    raw_dir = out_dir / "runs"
    raw_dir.mkdir(parents=True, exist_ok=True)
    per_run_rows: list[dict[str, Any]] = []
    agg_rows: list[dict[str, Any]] = []

    for n, r, w in QUORUMS:
        overrides = {"N": n, "R": r, "W": w}
        async with Cluster(config_path, log_dir=out_dir / "logs", overrides=overrides) as cluster:
            # Preload all 10,000 keys once per cluster launch and snapshot them.
            preload_spec = RunSpec(clients=16, ops=100, num_keys=num_keys, seed=1)
            base_contexts: dict[str, dict[str, int]] = {}
            await load_keys(cluster.config, preload_spec, base_contexts)
            await cluster.save_snapshot()

            for workload in WORKLOADS:
                # 1. Sweep client counts under Zipfian key popularity
                for clients in client_counts:
                    seed_metas: list[dict[str, Any]] = []
                    for seed in seeds:
                        await cluster.restore_snapshot()
                        run_id = f"norm_{workload}_zipf_c{clients}_n{n}r{r}w{w}_s{seed}"
                        spec = RunSpec(
                            workload=workload,
                            dist="zipf",
                            clients=clients,
                            ops=ops_per_run,
                            seed=seed,
                            num_keys=num_keys,
                            load=False,
                            run_id=run_id,
                        )
                        res = await run_load(cluster.config, spec, initial_contexts=base_contexts)
                        write_results(res, raw_dir / f"{run_id}.csv")
                        seed_metas.append(res.meta)
                        per_run_rows.append(
                            {
                                "scenario": "normal",
                                "workload": workload,
                                "dist": "zipf",
                                "clients": clients,
                                "N": n,
                                "R": r,
                                "W": w,
                                "quorum": f"({n},{r},{w})",
                                "seed": seed,
                                **res.meta["summary"],
                            }
                        )
                    agg = aggregate_runs(
                        seed_metas,
                        {
                            "scenario": "normal",
                            "workload": workload,
                            "dist": "zipf",
                            "clients": clients,
                            "N": n,
                            "R": r,
                            "W": w,
                            "quorum": f"({n},{r},{w})",
                        },
                    )
                    agg_rows.append(agg)
                    print(
                        f"[normal] W={workload} dist=zipf c={clients} ({n},{r},{w}) -> "
                        f"tput={agg['throughput_ops_s_mean']} ops/s, "
                        f"get_p50={agg['get_p50_ms_mean']}ms, put_p50={agg['put_p50_ms_mean']}ms, "
                        f"stale={agg['stale_read_rate_mean']}",
                        flush=True,
                    )

                # 2. Uniform baseline at reference client count (16 or max available)
                ref_clients = 16 if 16 in client_counts else client_counts[-1]
                seed_metas = []
                for seed in seeds:
                    await cluster.restore_snapshot()
                    run_id = f"norm_{workload}_uniform_c{ref_clients}_n{n}r{r}w{w}_s{seed}"
                    spec = RunSpec(
                        workload=workload,
                        dist="uniform",
                        clients=ref_clients,
                        ops=ops_per_run,
                        seed=seed,
                        num_keys=num_keys,
                        load=False,
                        run_id=run_id,
                    )
                    res = await run_load(cluster.config, spec, initial_contexts=base_contexts)
                    write_results(res, raw_dir / f"{run_id}.csv")
                    seed_metas.append(res.meta)
                    per_run_rows.append(
                        {
                            "scenario": "normal",
                            "workload": workload,
                            "dist": "uniform",
                            "clients": ref_clients,
                            "N": n,
                            "R": r,
                            "W": w,
                            "quorum": f"({n},{r},{w})",
                            "seed": seed,
                            **res.meta["summary"],
                        }
                    )
                agg = aggregate_runs(
                    seed_metas,
                    {
                        "scenario": "normal",
                        "workload": workload,
                        "dist": "uniform",
                        "clients": ref_clients,
                        "N": n,
                        "R": r,
                        "W": w,
                        "quorum": f"({n},{r},{w})",
                    },
                )
                agg_rows.append(agg)

    return per_run_rows, agg_rows


async def run_failure_matrix(
    config_path: Path,
    out_dir: Path,
    *,
    clients: int,
    num_keys: int,
    ops_per_run: int,
    seeds: tuple[int, ...],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Evaluate normal vs node_crash, rpc_delay, and bidirectional partition across quorums."""
    raw_dir = out_dir / "runs"
    raw_dir.mkdir(parents=True, exist_ok=True)
    per_run_rows: list[dict[str, Any]] = []
    agg_rows: list[dict[str, Any]] = []

    scenarios = ("normal", "node_crash", "rpc_delay", "partition")

    for n, r, w in QUORUMS:
        # Use 150ms rpc_timeout and 600ms request_timeout so partition timeouts are fast and measurable.
        overrides = {"N": n, "R": r, "W": w, "rpc_timeout_ms": 150, "request_timeout_ms": 600}
        async with Cluster(config_path, log_dir=out_dir / "logs", overrides=overrides) as cluster:
            preload_spec = RunSpec(clients=16, ops=100, num_keys=num_keys, seed=1)
            base_contexts: dict[str, dict[str, int]] = {}
            await load_keys(cluster.config, preload_spec, base_contexts)
            await cluster.save_snapshot()

            for scenario in scenarios:
                # Reset cluster state before applying the scenario's fault
                if not cluster.is_alive("n5"):
                    cluster.start_node("n5")
                    await cluster.wait_ready(["n5"])
                    base_contexts = {}
                    await load_keys(cluster.config, preload_spec, base_contexts)
                    await cluster.save_snapshot()
                await cluster.heal()

                for workload in WORKLOADS:
                    seed_metas: list[dict[str, Any]] = []
                    for seed in seeds:
                        if not cluster.is_alive("n5") and scenario != "node_crash":
                            cluster.start_node("n5")
                            await cluster.wait_ready(["n5"])
                        await cluster.heal()
                        await cluster.restore_snapshot()

                        run_cfg = cluster.config
                        if scenario == "node_crash":
                            if cluster.is_alive("n5"):
                                cluster.kill("n5")
                            run_cfg = _without_node(cluster.config, "n5")
                        elif scenario == "rpc_delay":
                            await cluster.delay_node("n5", 45.0)
                        elif scenario == "partition":
                            await cluster.partition(["n1", "n2", "n3"], ["n4", "n5"])

                        run_id = f"fail_{scenario}_{workload}_c{clients}_n{n}r{r}w{w}_s{seed}"
                        spec = RunSpec(
                            workload=workload,
                            dist="zipf",
                            clients=clients,
                            ops=ops_per_run,
                            seed=seed,
                            num_keys=num_keys,
                            load=False,
                            run_id=run_id,
                        )
                        res = await run_load(run_cfg, spec, initial_contexts=base_contexts)
                        write_results(res, raw_dir / f"{run_id}.csv")
                        seed_metas.append(res.meta)
                        per_run_rows.append(
                            {
                                "scenario": scenario,
                                "workload": workload,
                                "dist": "zipf",
                                "clients": clients,
                                "N": n,
                                "R": r,
                                "W": w,
                                "quorum": f"({n},{r},{w})",
                                "seed": seed,
                                **res.meta["summary"],
                            }
                        )
                    agg = aggregate_runs(
                        seed_metas,
                        {
                            "scenario": scenario,
                            "workload": workload,
                            "dist": "zipf",
                            "clients": clients,
                            "N": n,
                            "R": r,
                            "W": w,
                            "quorum": f"({n},{r},{w})",
                        },
                    )
                    agg_rows.append(agg)
                    print(
                        f"[{scenario}] W={workload} ({n},{r},{w}) -> "
                        f"ok={agg['success_rate_mean']:.3f}, "
                        f"get_p99={agg['get_p99_ms_mean']}ms, put_p99={agg['put_p99_ms_mean']}ms, "
                        f"stale={agg['stale_read_rate_mean']}, "
                        f"timeout_writes={agg['timed_out_writes_total']}",
                        flush=True,
                    )

    return per_run_rows, agg_rows


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames: list[str] = []
    for r in rows:
        for k in r.keys():
            if k not in fieldnames and k != "errors":
                fieldnames.append(k)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


async def run_all(args: argparse.Namespace) -> None:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    config_path = Path(args.config)

    # 1. Key reassignment experiment (5 -> 6 nodes)
    reassignment_rows = evaluate_reassignment(num_keys=args.num_keys)
    save_reassignment(reassignment_rows, out_dir)

    # 2. Virtual node load balance experiment (1, 16, 64 vnodes)
    vnode_data = evaluate_vnode_balance(num_keys=args.num_keys)
    save_vnode_balance(vnode_data, out_dir)

    # 3. Normal matrix
    client_counts = tuple(int(x) for x in args.client_counts.split(","))
    seeds = tuple(int(x) for x in args.seeds.split(","))
    norm_runs, norm_agg = await run_normal_matrix(
        config_path,
        out_dir,
        client_counts=client_counts,
        num_keys=args.num_keys,
        ops_per_run=args.ops,
        seeds=seeds,
    )
    _write_csv(out_dir / "runs_normal.csv", norm_runs)
    _write_csv(out_dir / "summary_normal.csv", norm_agg)
    with open(out_dir / "summary_normal.json", "w") as f:
        json.dump(norm_agg, f, indent=2)

    # 4. Failure matrix
    fail_clients = 8 if 8 in client_counts else client_counts[-1]
    fail_runs, fail_agg = await run_failure_matrix(
        config_path,
        out_dir,
        clients=fail_clients,
        num_keys=args.num_keys,
        ops_per_run=args.failure_ops,
        seeds=seeds,
    )
    _write_csv(out_dir / "runs_failures.csv", fail_runs)
    _write_csv(out_dir / "summary_failures.csv", fail_agg)
    with open(out_dir / "summary_failures.json", "w") as f:
        json.dump(fail_agg, f, indent=2)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full MiniDynamo experiment matrix")
    parser.add_argument("--config", default=str(PROJECT_ROOT / "configs" / "cluster5.json"))
    parser.add_argument("--out-dir", default=str(PROJECT_ROOT / "results"))
    parser.add_argument("--num-keys", type=int, default=10_000)
    parser.add_argument("--client-counts", default="1,4,8,16,32")
    parser.add_argument("--ops", type=int, default=1200, help="operations per normal run")
    parser.add_argument("--failure-ops", type=int, default=800, help="operations per failure run")
    parser.add_argument("--seeds", default="1,2,3")
    args = parser.parse_args()
    asyncio.run(run_all(args))


if __name__ == "__main__":
    main()
