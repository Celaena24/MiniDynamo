"""Experiment: Key reassignment when adding a 6th node (n6) to a 5-node cluster.

Compares consistent hashing (with virtual nodes) against hash modulo node count
(hash(key) % num_nodes) over the 10,000 synthetic keys (user0 .. user9999).

Usage:
    python -m experiments.reassignment
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

from loadgen.workload import key_name
from minidynamo.ring import Ring, hash_key

PROJECT_ROOT = Path(__file__).resolve().parent.parent
NODES_5 = ["n1", "n2", "n3", "n4", "n5"]
NODES_6 = ["n1", "n2", "n3", "n4", "n5", "n6"]


def evaluate_reassignment(
    num_keys: int = 10_000,
    vnode_counts: tuple[int, ...] = (1, 16, 64, 128),
    n_replicas: int = 3,
) -> list[dict[str, Any]]:
    keys = [key_name(i) for i in range(num_keys)]
    rows: list[dict[str, Any]] = []

    # 1. Baseline: hash(key) % num_nodes
    mod_primary_moved = 0
    mod_replica_moved = 0
    total_replica_slots = num_keys * n_replicas
    for k in keys:
        h = hash_key(k)
        old_primary = NODES_5[h % 5]
        new_primary = NODES_6[h % 6]
        if old_primary != new_primary:
            mod_primary_moved += 1
        old_replicas = {NODES_5[(h + i) % 5] for i in range(n_replicas)}
        new_replicas = {NODES_6[(h + i) % 6] for i in range(n_replicas)}
        mod_replica_moved += len(new_replicas - old_replicas)

    rows.append(
        {
            "scheme": "hash_mod_n",
            "vnodes": 0,
            "num_keys": num_keys,
            "primary_keys_moved": mod_primary_moved,
            "primary_fraction_moved": round(mod_primary_moved / num_keys, 4),
            "ideal_primary_fraction": round(5 / 6, 4),
            "replica_assignments_changed": mod_replica_moved,
            "replica_fraction_changed": round(mod_replica_moved / total_replica_slots, 4),
            "only_moves_to_n6": False,
        }
    )

    # 2. Consistent hashing across virtual node counts
    for vnodes in vnode_counts:
        ring5 = Ring(NODES_5, vnodes=vnodes)
        ring6 = Ring(NODES_6, vnodes=vnodes)
        primary_moved = 0
        replica_moved = 0
        only_to_n6 = True
        for k in keys:
            old_p = ring5.lookup(k)
            new_p = ring6.lookup(k)
            if old_p != new_p:
                primary_moved += 1
                if new_p != "n6":
                    only_to_n6 = False
            old_r = set(ring5.preference_list(k, n_replicas))
            new_r = set(ring6.preference_list(k, n_replicas))
            replica_moved += len(new_r - old_r)

        rows.append(
            {
                "scheme": f"consistent_hashing_v{vnodes}",
                "vnodes": vnodes,
                "num_keys": num_keys,
                "primary_keys_moved": primary_moved,
                "primary_fraction_moved": round(primary_moved / num_keys, 4),
                "ideal_primary_fraction": round(1 / 6, 4),
                "replica_assignments_changed": replica_moved,
                "replica_fraction_changed": round(replica_moved / total_replica_slots, 4),
                "only_moves_to_n6": only_to_n6,
            }
        )

    return rows


def save_reassignment(rows: list[dict[str, Any]], out_dir: str | Path = PROJECT_ROOT / "results") -> tuple[Path, Path]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "reassignment.csv"
    json_path = out_dir / "reassignment.json"
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    with open(json_path, "w") as f:
        json.dump(rows, f, indent=2)
    return csv_path, json_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate key reassignment when adding a 6th node")
    parser.add_argument("--num-keys", type=int, default=10_000)
    parser.add_argument("--out-dir", default=str(PROJECT_ROOT / "results"))
    args = parser.parse_args()

    rows = evaluate_reassignment(num_keys=args.num_keys)
    csv_path, json_path = save_reassignment(rows, args.out_dir)
    print(json.dumps(rows, indent=2))
    print(f"wrote {csv_path} and {json_path}")


if __name__ == "__main__":
    main()
