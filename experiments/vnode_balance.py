"""Experiment: Load balance across virtual-node counts (1, 16, and 64 vnodes).

Measures:
  1. Hash-ring token-space ownership fraction per node.
  2. Primary key ownership (N=1) and replica key ownership (N=3) over 10,000 keys.
  3. Request load balance across nodes under Uniform and Zipfian (theta=0.99)
     key popularity across 3 fixed seeds.

Usage:
    python -m experiments.vnode_balance
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from pathlib import Path
from typing import Any

import numpy as np

from loadgen.workload import DEFAULT_THETA, key_name, make_key_dist
from minidynamo.ring import Ring

PROJECT_ROOT = Path(__file__).resolve().parent.parent
NODES_5 = ["n1", "n2", "n3", "n4", "n5"]


def evaluate_vnode_balance(
    vnode_counts: tuple[int, ...] = (1, 16, 64),
    num_keys: int = 10_000,
    num_samples: int = 50_000,
    seeds: tuple[int, ...] = (1, 2, 3),
    n_replicas: int = 3,
) -> dict[str, Any]:
    keys = [key_name(i) for i in range(num_keys)]
    summary_rows: list[dict[str, Any]] = []
    per_node_rows: list[dict[str, Any]] = []

    for vnodes in vnode_counts:
        ring = Ring(NODES_5, vnodes=vnodes)
        ownership = ring.ownership()

        primary_counts = dict.fromkeys(NODES_5, 0)
        replica_counts = dict.fromkeys(NODES_5, 0)
        key_primary = [ring.lookup(k) for k in keys]
        key_replicas = [ring.preference_list(k, n_replicas) for k in keys]

        for p in key_primary:
            primary_counts[p] += 1
        for pref in key_replicas:
            for r in pref:
                replica_counts[r] += 1

        primary_shares = [primary_counts[n] / num_keys for n in NODES_5]
        replica_shares = [replica_counts[n] / (num_keys * n_replicas) for n in NODES_5]
        ring_shares = [ownership[n] for n in NODES_5]

        # Sample request load across seeds for both uniform and zipf distributions.
        dist_stats: dict[str, dict[str, float]] = {}
        for dist_name in ("uniform", "zipf"):
            seed_cvs: list[float] = []
            seed_max_min: list[float] = []
            node_load_accum = dict.fromkeys(NODES_5, 0.0)
            for s in seeds:
                dist = make_key_dist(dist_name, num_keys, seed=s, theta=DEFAULT_THETA)
                rng = np.random.default_rng([s, 999])
                sampled_indices = dist.sample(rng, num_samples)
                counts = dict.fromkeys(NODES_5, 0)
                for idx in sampled_indices:
                    counts[key_primary[int(idx)]] += 1
                shares = [counts[n] / num_samples for n in NODES_5]
                mean_s = statistics.mean(shares)
                stdev_s = statistics.pstdev(shares)
                seed_cvs.append(stdev_s / mean_s if mean_s > 0 else 0.0)
                seed_max_min.append(max(shares) / min(shares) if min(shares) > 0 else float("inf"))
                for n in NODES_5:
                    node_load_accum[n] += counts[n] / (num_samples * len(seeds))
            dist_stats[dist_name] = {
                "cv_mean": round(statistics.mean(seed_cvs), 4),
                "max_over_min": round(statistics.mean(seed_max_min), 4),
                **{f"node_{n}": round(node_load_accum[n], 4) for n in NODES_5},
            }

        for n in NODES_5:
            per_node_rows.append(
                {
                    "vnodes": vnodes,
                    "node": n,
                    "ring_share": round(ownership[n], 4),
                    "primary_keys": primary_counts[n],
                    "primary_share": round(primary_counts[n] / num_keys, 4),
                    "replica_keys": replica_counts[n],
                    "replica_share": round(replica_counts[n] / (num_keys * n_replicas), 4),
                    "uniform_req_share": dist_stats["uniform"][f"node_{n}"],
                    "zipf_req_share": dist_stats["zipf"][f"node_{n}"],
                }
            )

        mean_primary = statistics.mean(primary_shares)
        summary_rows.append(
            {
                "vnodes": vnodes,
                "num_keys": num_keys,
                "ring_share_stdev": round(statistics.pstdev(ring_shares), 4),
                "ring_share_min": round(min(ring_shares), 4),
                "ring_share_max": round(max(ring_shares), 4),
                "primary_key_stdev": round(statistics.pstdev(primary_shares), 4),
                "primary_key_cv": round(statistics.pstdev(primary_shares) / mean_primary, 4),
                "primary_keys_min": min(primary_counts.values()),
                "primary_keys_max": max(primary_counts.values()),
                "replica_key_stdev": round(statistics.pstdev(replica_shares), 4),
                "uniform_req_cv": dist_stats["uniform"]["cv_mean"],
                "zipf_req_cv": dist_stats["zipf"]["cv_mean"],
            }
        )

    return {"summary": summary_rows, "per_node": per_node_rows}


def save_vnode_balance(data: dict[str, Any], out_dir: str | Path = PROJECT_ROOT / "results") -> tuple[Path, Path]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "vnode_balance.csv"
    json_path = out_dir / "vnode_balance.json"
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(data["per_node"][0].keys()))
        writer.writeheader()
        writer.writerows(data["per_node"])
    with open(json_path, "w") as f:
        json.dump(data, f, indent=2)
    return csv_path, json_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate virtual node load balance (1, 16, 64 vnodes)")
    parser.add_argument("--num-keys", type=int, default=10_000)
    parser.add_argument("--out-dir", default=str(PROJECT_ROOT / "results"))
    args = parser.parse_args()

    data = evaluate_vnode_balance(num_keys=args.num_keys)
    csv_path, json_path = save_vnode_balance(data, args.out_dir)
    print(json.dumps(data["summary"], indent=2))
    print(f"wrote {csv_path} and {json_path}")


if __name__ == "__main__":
    main()
