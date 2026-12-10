"""Tests for reassignment and virtual-node load balance experiment modules."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from experiments.plot_results import plot_reassignment, plot_vnode_balance
from experiments.reassignment import evaluate_reassignment, save_reassignment
from experiments.vnode_balance import evaluate_vnode_balance, save_vnode_balance

RESULTS = Path(__file__).resolve().parent.parent / "results"
STRICT_QUORUMS = ("(3,2,2)", "(3,1,3)")


def read_summary(name):
    with open(RESULTS / name) as f:
        return list(csv.DictReader(f))


def test_reassignment_consistent_vs_modulo(tmp_path):
    rows = evaluate_reassignment(num_keys=2000, vnode_counts=(1, 16, 64))
    by_scheme = {r["scheme"]: r for r in rows}

    # Modulo hashing moves ~5/6 (83.3%) of keys
    assert 0.78 < by_scheme["hash_mod_n"]["primary_fraction_moved"] < 0.88
    assert not by_scheme["hash_mod_n"]["only_moves_to_n6"]

    # Consistent hashing with 64 vnodes moves ~1/6 (16.7%) of keys, and ONLY to n6
    ch64 = by_scheme["consistent_hashing_v64"]
    assert 0.10 < ch64["primary_fraction_moved"] < 0.25
    assert ch64["only_moves_to_n6"] is True

    csv_p, json_p = save_reassignment(rows, tmp_path)
    assert csv_p.exists() and json_p.exists()
    plot_p = plot_reassignment(tmp_path, tmp_path)
    assert plot_p is not None and plot_p.exists()


def test_vnode_balance_1_16_64(tmp_path):
    data = evaluate_vnode_balance(vnode_counts=(1, 16, 64), num_keys=2000, num_samples=10_000, seeds=(1, 2))
    summaries = {r["vnodes"]: r for r in data["summary"]}
    assert set(summaries) == {1, 16, 64}
    # Higher vnode counts reduce key-ownership and ring-share standard deviation
    assert summaries[64]["ring_share_stdev"] < summaries[16]["ring_share_stdev"] < summaries[1]["ring_share_stdev"]
    assert summaries[64]["primary_key_cv"] < summaries[1]["primary_key_cv"]

    csv_p, json_p = save_vnode_balance(data, tmp_path)
    assert csv_p.exists() and json_p.exists()
    plot_p = plot_vnode_balance(tmp_path, tmp_path)
    assert plot_p is not None and plot_p.exists()


# ------------------------------------------- committed results in results/


def test_committed_reassignment_matches_theory():
    rows = {r["scheme"]: r for r in json.loads((RESULTS / "reassignment.json").read_text())}
    assert abs(rows["hash_mod_n"]["primary_fraction_moved"] - 5 / 6) < 0.01
    assert rows["hash_mod_n"]["only_moves_to_n6"] is False
    consistent = [r for s, r in rows.items() if s.startswith("consistent_hashing")]
    assert consistent and all(r["only_moves_to_n6"] for r in consistent)
    assert all(r["primary_fraction_moved"] < 0.25 for r in consistent)


def test_committed_vnode_balance_improves_with_more_vnodes():
    summary = {r["vnodes"]: r for r in json.loads((RESULTS / "vnode_balance.json").read_text())["summary"]}
    cvs = [summary[v]["primary_key_cv"] for v in (1, 16, 64)]
    assert cvs[0] > cvs[1] > cvs[2]
    assert all(r["num_keys"] == 10_000 for r in summary.values())


def test_committed_normal_runs_succeed_and_strict_quorums_never_read_stale():
    rows = read_summary("summary_normal.csv")
    assert rows and all(float(r["success_rate_mean"]) == 1.0 for r in rows)
    strict = [r for r in rows if r["quorum"] in STRICT_QUORUMS]
    assert strict and all(int(r["stale_reads_total"]) == 0 for r in strict)


def test_committed_failure_runs_match_quorum_tradeoffs():
    rows = {(r["scenario"], r["workload"], r["quorum"]): r for r in read_summary("summary_failures.csv")}
    for wl in ("A", "B"):
        # W=1, R=1 keeps serving through a crash; strict quorums never read stale data.
        assert float(rows[("node_crash", wl, "(3,1,1)")]["success_rate_mean"]) == 1.0
        for q in STRICT_QUORUMS:
            assert int(rows[("partition", wl, q)]["stale_reads_total"]) == 0
        # (3,1,1) trades consistency for availability under a partition.
        assert float(rows[("partition", wl, "(3,1,1)")]["stale_read_rate_mean"]) > 0
