"""Generate Matplotlib charts from MiniDynamo experiment results.

Produces charts in ``results/plots/``:
  1. ``reassignment.png``: Key reassignment when adding a 6th node (consistent hashing vs hash % N).
  2. ``vnode_balance.png``: Load balance across 1, 16, and 64 virtual nodes per physical node.
  3. ``latency_by_quorum.png``: GET and PUT p50/p99 latency across (3,1,1), (3,2,2), (3,1,3) for Workloads A and B.
  4. ``throughput_vs_clients.png``: Throughput and p99 latency vs concurrent client count across quorums.
  5. ``failures_comparison.png``: Success rate, p99 latency, and stale reads under normal, node crash, RPC delay, and partition.
  6. ``stale_reads.png``: Stale-read rate and timed-out write tracking across quorum configurations.

Usage:
    python -m experiments.plot_results --results-dir results
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent

COLORS = {
    "(3,1,1)": "#2b5c8f",
    "(3,2,2)": "#388e3c",
    "(3,1,3)": "#d95f02",
}


def plot_reassignment(results_dir: Path, plots_dir: Path) -> Path | None:
    path = results_dir / "reassignment.json"
    if not path.exists():
        return None
    rows: list[dict[str, Any]] = json.loads(path.read_text())

    labels = []
    primary_pct = []
    replica_pct = []
    for r in rows:
        if r["scheme"] == "hash_mod_n":
            labels.append("hash(k) % N")
        else:
            labels.append(f"Consistent\n({r['vnodes']} vnodes)")
        primary_pct.append(r["primary_fraction_moved"] * 100)
        replica_pct.append(r["replica_fraction_changed"] * 100)

    x = np.arange(len(labels))
    width = 0.36

    fig, ax = plt.subplots(figsize=(8, 4.8), dpi=150)
    b1 = ax.bar(x - width / 2, primary_pct, width, label="Primary Owner Moved (%)", color="#2b5c8f")
    b2 = ax.bar(x + width / 2, replica_pct, width, label="Replica Slot Changed (N=3) (%)", color="#e08214")
    ax.axhline(100 / 6, color="#333333", linestyle="--", linewidth=1.0, label="Ideal Minimum (1/6 = 16.7%)")

    ax.set_ylabel("Keys Reassigned (%)")
    ax.set_title("Key Reassignment When Adding 6th Node (10,000 Keys)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 100)
    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h:.1f}%",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8,
            )

    fig.tight_layout()
    out = plots_dir / "reassignment.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def plot_vnode_balance(results_dir: Path, plots_dir: Path) -> Path | None:
    path = results_dir / "vnode_balance.json"
    if not path.exists():
        return None
    data = json.loads(path.read_text())
    per_node: list[dict[str, Any]] = data["per_node"]
    vnode_list = sorted({r["vnodes"] for r in per_node})
    nodes = ["n1", "n2", "n3", "n4", "n5"]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), dpi=150)

    # Panel 1: Primary keys per physical node for vnodes = 1, 16, 64
    ax = axes[0]
    x = np.arange(len(nodes))
    width = 0.25
    palette = ["#c51b7d", "#2b5c8f", "#388e3c"]
    for idx, v in enumerate(vnode_list):
        sub = {r["node"]: r["primary_keys"] for r in per_node if r["vnodes"] == v}
        vals = [sub[n] for n in nodes]
        ax.bar(x + (idx - 1) * width, vals, width, label=f"{v} vnodes", color=palette[idx % len(palette)])
    ax.axhline(2000, color="#333333", linestyle="--", linewidth=1.0, label="Ideal (2,000 keys)")
    ax.set_xticks(x)
    ax.set_xticklabels(nodes)
    ax.set_ylabel("Primary Keys Owned (out of 10,000)")
    ax.set_title("Per-Node Key Ownership by Virtual Node Count")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    # Panel 2: Coefficient of Variation (CV) across metrics
    ax2 = axes[1]
    summary = data["summary"]
    vx = np.arange(len(summary))
    w2 = 0.25
    ring_sd = [s["ring_share_stdev"] / 0.20 for s in summary]
    prim_cv = [s["primary_key_cv"] for s in summary]
    zipf_cv = [s["zipf_req_cv"] for s in summary]
    ax2.bar(vx - w2, ring_sd, w2, label="Ring Token Share CV", color="#2b5c8f")
    ax2.bar(vx, prim_cv, w2, label="10k Keys Primary CV", color="#388e3c")
    ax2.bar(vx + w2, zipf_cv, w2, label="Zipf Request Load CV", color="#d95f02")
    ax2.set_xticks(vx)
    ax2.set_xticklabels([f"{s['vnodes']} vnodes" for s in summary])
    ax2.set_ylabel("Coefficient of Variation (stdev / mean)")
    ax2.set_title("Load Imbalance Decreases with More Virtual Nodes")
    ax2.legend()
    ax2.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    out = plots_dir / "vnode_balance.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def plot_latency_by_quorum(results_dir: Path, plots_dir: Path) -> Path | None:
    path = results_dir / "summary_normal.json"
    if not path.exists():
        return None
    rows: list[dict[str, Any]] = json.loads(path.read_text())
    zipf_rows = [r for r in rows if r["dist"] == "zipf"]
    if not zipf_rows:
        return None
    # Pick mid/high concurrency (e.g. 16 clients, or max available)
    avail_clients = sorted({r["clients"] for r in zipf_rows})
    target_c = 16 if 16 in avail_clients else avail_clients[-1]

    quorums = ["(3,1,1)", "(3,2,2)", "(3,1,3)"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), dpi=150, sharey=True)

    for idx, workload in enumerate(["A", "B"]):
        ax = axes[idx]
        sub = {r["quorum"]: r for r in zipf_rows if r["workload"] == workload and r["clients"] == target_c}
        x = np.arange(len(quorums))
        width = 0.20

        get_p50 = [sub[q]["get_p50_ms_mean"] or 0 for q in quorums]
        get_p99 = [sub[q]["get_p99_ms_mean"] or 0 for q in quorums]
        put_p50 = [sub[q]["put_p50_ms_mean"] or 0 for q in quorums]
        put_p99 = [sub[q]["put_p99_ms_mean"] or 0 for q in quorums]

        get_p50_sd = [sub[q]["get_p50_ms_sd"] or 0 for q in quorums]
        get_p99_sd = [sub[q]["get_p99_ms_sd"] or 0 for q in quorums]
        put_p50_sd = [sub[q]["put_p50_ms_sd"] or 0 for q in quorums]
        put_p99_sd = [sub[q]["put_p99_ms_sd"] or 0 for q in quorums]

        ax.bar(x - 1.5 * width, get_p50, width, yerr=get_p50_sd, capsize=3, label="GET p50", color="#4a90d9")
        ax.bar(x - 0.5 * width, get_p99, width, yerr=get_p99_sd, capsize=3, label="GET p99", color="#1b4f72")
        ax.bar(x + 0.5 * width, put_p50, width, yerr=put_p50_sd, capsize=3, label="PUT p50", color="#f5b041")
        ax.bar(x + 1.5 * width, put_p99, width, yerr=put_p99_sd, capsize=3, label="PUT p99", color="#b9770e")

        ax.set_xticks(x)
        ax.set_xticklabels(quorums)
        w_desc = "50% Read / 50% Update" if workload == "A" else "95% Read / 5% Update"
        ax.set_title(f"Workload {workload} ({w_desc}, {target_c} clients)")
        ax.set_xlabel("Quorum (N, R, W)")
        if idx == 0:
            ax.set_ylabel("Latency (ms)")
        ax.legend()
        ax.grid(axis="y", alpha=0.3)

    fig.suptitle("GET/PUT p50 & p99 Latency by Quorum Configuration (Mean ± SD over 3 Seeds)", y=1.02)
    fig.tight_layout()
    out = plots_dir / "latency_by_quorum.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_throughput_vs_clients(results_dir: Path, plots_dir: Path) -> Path | None:
    path = results_dir / "summary_normal.json"
    if not path.exists():
        return None
    rows: list[dict[str, Any]] = json.loads(path.read_text())
    zipf_rows = [r for r in rows if r["dist"] == "zipf"]
    if not zipf_rows:
        return None

    quorums = ["(3,1,1)", "(3,2,2)", "(3,1,3)"]
    fig, axes = plt.subplots(2, 2, figsize=(11, 8.2), dpi=150)

    for col, workload in enumerate(["A", "B"]):
        ax_tput = axes[0][col]
        ax_lat = axes[1][col]
        for q in quorums:
            sub = sorted(
                [r for r in zipf_rows if r["workload"] == workload and r["quorum"] == q],
                key=lambda r: r["clients"],
            )
            if not sub:
                continue
            cs = [r["clients"] for r in sub]
            tputs = [r["throughput_ops_s_mean"] or 0 for r in sub]
            tput_sds = [r["throughput_ops_s_sd"] or 0 for r in sub]
            p99s = [r["all_p99_ms_mean"] or 0 for r in sub]
            p99_sds = [r["all_p99_ms_sd"] or 0 for r in sub]

            ax_tput.errorbar(cs, tputs, yerr=tput_sds, marker="o", capsize=3, label=q, color=COLORS[q])
            ax_lat.errorbar(cs, p99s, yerr=p99_sds, marker="s", capsize=3, label=q, color=COLORS[q])

        ax_tput.set_title(f"Workload {workload}: Throughput vs Clients")
        ax_tput.set_xlabel("Concurrent Clients")
        ax_tput.set_ylabel("Throughput (ops/s)")
        ax_tput.legend()
        ax_tput.grid(alpha=0.3)

        ax_lat.set_title(f"Workload {workload}: Overall p99 Latency vs Clients")
        ax_lat.set_xlabel("Concurrent Clients")
        ax_lat.set_ylabel("p99 Latency (ms)")
        ax_lat.legend()
        ax_lat.grid(alpha=0.3)

    fig.tight_layout()
    out = plots_dir / "throughput_vs_clients.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def plot_failures_and_staleness(results_dir: Path, plots_dir: Path) -> list[Path]:
    path = results_dir / "summary_failures.json"
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = json.loads(path.read_text())
    if not rows:
        return []

    scenarios = ["normal", "node_crash", "rpc_delay", "partition"]
    scen_labels = ["Normal", "Node Crash\n(1 replica dead)", "RPC Delay\n(+45ms on n5)", "Partition\n({n1,n2,n3}|{n4,n5})"]
    quorums = ["(3,1,1)", "(3,2,2)", "(3,1,3)"]

    # Plot 1: Success Rate and p99 Latency under Workload A across failure scenarios
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8), dpi=150)
    wa = [r for r in rows if r["workload"] == "A"]
    x = np.arange(len(scenarios))
    width = 0.25

    for idx, q in enumerate(quorums):
        sub = {r["scenario"]: r for r in wa if r["quorum"] == q}
        succ = [(sub[s]["success_rate_mean"] or 0) * 100 if s in sub else 0 for s in scenarios]
        p99 = [(sub[s]["all_p99_ms_mean"] or 0) if s in sub else 0 for s in scenarios]
        axes[0].bar(x + (idx - 1) * width, succ, width, label=q, color=COLORS[q])
        axes[1].bar(x + (idx - 1) * width, p99, width, label=q, color=COLORS[q])

    axes[0].set_xticks(x)
    axes[0].set_xticklabels(scen_labels)
    axes[0].set_ylabel("Request Success Rate (%)")
    axes[0].set_ylim(0, 108)
    axes[0].set_title("Workload A: Availability Under Failures")
    axes[0].legend()
    axes[0].grid(axis="y", alpha=0.3)

    axes[1].set_xticks(x)
    axes[1].set_xticklabels(scen_labels)
    axes[1].set_ylabel("Overall p99 Latency (ms)")
    axes[1].set_title("Workload A: Tail Latency (p99) Under Failures")
    axes[1].legend()
    axes[1].grid(axis="y", alpha=0.3)

    fig.tight_layout()
    out1 = plots_dir / "failures_comparison.png"
    fig.savefig(out1)
    plt.close(fig)

    # Plot 2: Stale-read rate and timed-out writes across quorums & scenarios
    fig2, axes2 = plt.subplots(1, 2, figsize=(11.5, 4.8), dpi=150)
    for idx, q in enumerate(quorums):
        sub = {r["scenario"]: r for r in wa if r["quorum"] == q}
        stale_pct = [(sub[s]["stale_read_rate_mean"] or 0) * 100 if s in sub else 0 for s in scenarios]
        to_writes = [sub[s]["timed_out_writes_total"] if s in sub else 0 for s in scenarios]
        axes2[0].bar(x + (idx - 1) * width, stale_pct, width, label=q, color=COLORS[q])
        axes2[1].bar(x + (idx - 1) * width, to_writes, width, label=q, color=COLORS[q])

    axes2[0].set_xticks(x)
    axes2[0].set_xticklabels(scen_labels)
    axes2[0].set_ylabel("Stale Read Rate (%)")
    axes2[0].set_title("Confirmed-Write Stale Read Rate by Quorum")
    axes2[0].legend()
    axes2[0].grid(axis="y", alpha=0.3)

    axes2[1].set_xticks(x)
    axes2[1].set_xticklabels(scen_labels)
    axes2[1].set_ylabel("Timed-Out / Failed Quorum Writes (Total)")
    axes2[1].set_title("Unconfirmed / Timed-Out Writes Tracked Separately")
    axes2[1].legend()
    axes2[1].grid(axis="y", alpha=0.3)

    fig2.tight_layout()
    out2 = plots_dir / "stale_reads.png"
    fig2.savefig(out2)
    plt.close(fig2)

    return [out1, out2]


def generate_all_plots(results_dir: str | Path = PROJECT_ROOT / "results") -> list[Path]:
    results_dir = Path(results_dir)
    plots_dir = results_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    generated: list[Path] = []
    for fn in (plot_reassignment, plot_vnode_balance, plot_latency_by_quorum, plot_throughput_vs_clients):
        out = fn(results_dir, plots_dir)
        if out is not None:
            generated.append(out)
    generated.extend(plot_failures_and_staleness(results_dir, plots_dir))
    return generated


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot MiniDynamo experiment results")
    parser.add_argument("--results-dir", default=str(PROJECT_ROOT / "results"))
    args = parser.parse_args()
    paths = generate_all_plots(args.results_dir)
    for p in paths:
        print(f"wrote {p}")


if __name__ == "__main__":
    main()
